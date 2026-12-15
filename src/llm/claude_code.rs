//! Runs the LLM stages on a Claude subscription by driving the local `claude` CLI in print mode.
//! Every session is isolated from the user's settings, hooks, MCP servers and CLAUDE.md files.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::config::{expand_tilde, ClaudeCodeConfig};

pub struct ClaudeCode {
    command: String,
    oauth_token_file: String,
    workdir: PathBuf,
    /// A correction session started ahead of time, with the arguments it was started with.
    warm: Mutex<Option<(Vec<String>, Session)>>,
}

impl ClaudeCode {
    pub fn new(cfg: &ClaudeCodeConfig, workdir: PathBuf) -> ClaudeCode {
        let command = expand_tilde(&cfg.command).display().to_string();
        ClaudeCode { command, oauth_token_file: cfg.oauth_token_file.clone(), workdir, warm: Mutex::new(None) }
    }

    pub fn installed(&self) -> bool {
        if self.command.contains('/') {
            std::path::Path::new(&self.command).exists()
        } else {
            crate::desktop::which(&self.command)
        }
    }

    /// A `claude` command that can only authenticate with the subscription.
    pub fn base_command(&self) -> Result<Command> {
        let mut cmd = Command::new(&self.command);
        // API credentials in the environment take precedence over the subscription login, and
        // CLAUDE_CODE_* is set when cheapspr itself was started from a Claude Code session.
        for (k, _) in std::env::vars_os() {
            let k = k.to_string_lossy().into_owned();
            let inherited = k.starts_with("CLAUDE_CODE_") && k != "CLAUDE_CODE_OAUTH_TOKEN";
            if inherited || k.starts_with("ANTHROPIC_") || k == "CLAUDECODE" || k == "CLAUDE_EFFORT" {
                cmd.env_remove(&k);
            }
        }
        if !self.oauth_token_file.is_empty() {
            let path = expand_tilde(&self.oauth_token_file);
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            let token = text.trim();
            if token.is_empty() {
                bail!("{} is empty", path.display());
            }
            cmd.env("CLAUDE_CODE_OAUTH_TOKEN", token);
        }
        std::fs::create_dir_all(&self.workdir).with_context(|| format!("creating {}", self.workdir.display()))?;
        cmd.current_dir(&self.workdir).kill_on_drop(true);
        Ok(cmd)
    }

    /// Describe the active login, or fail when there is none.
    pub async fn login(&self) -> Result<String> {
        let out = self.base_command()?.args(["auth", "status"]).stdin(Stdio::null()).output();
        let out = tokio::time::timeout(Duration::from_secs(10), out).await.context("claude auth status")?;
        let out = out.with_context(|| format!("starting {}", self.command))?;
        let v: Value = serde_json::from_slice(&out.stdout).context("unexpected output of claude auth status")?;
        if v["loggedIn"] != true {
            bail!("not logged in (run `claude auth login`, or set llm.claude_code.oauth_token_file)");
        }
        let method = v["authMethod"].as_str().unwrap_or("unknown");
        Ok(format!("logged in, {}", v["subscriptionType"].as_str().unwrap_or(method)))
    }

    pub fn spawn(&self, args: &[String], env: &[(&str, &str)]) -> Result<Session> {
        let mut cmd = self.base_command()?;
        cmd.args([
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--setting-sources=",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--permission-mode",
            "dontAsk",
        ]);
        let mut child = cmd
            .args(args)
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting {}", self.command))?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("claude has no stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("claude has no stdout"))?;
        let stderr = Arc::new(Mutex::new(String::new()));
        if let Some(mut pipe) = child.stderr.take() {
            let out = Arc::clone(&stderr);
            tokio::spawn(async move {
                let mut buf = [0u8; 2048];
                while let Ok(n @ 1..) = pipe.read(&mut buf).await {
                    let mut s = out.lock().unwrap_or_else(|e| e.into_inner());
                    if s.len() < 4000 {
                        s.push_str(&String::from_utf8_lossy(&buf[..n]));
                    }
                }
            });
        }
        Ok(Session {
            _child: child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            stderr,
            started: Instant::now(),
            log: vec![],
        })
    }

    /// Start a session for a later `ask` with the same arguments, unless one is already waiting.
    pub fn prepare(&self, args: Vec<String>) {
        let mut slot = self.warm.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        match self.spawn(&args, NO_THINKING) {
            Ok(s) => *slot = Some((args, s)),
            Err(e) => tracing::debug!("preparing claude: {e:#}"),
        }
    }

    /// Stop a prepared session that was not used.
    pub fn release(&self) {
        self.warm.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    /// A 400 can mean that this CLI or model does not accept `NO_THINKING`.
    async fn retry_thinking(&self, e: anyhow::Error, args: &[String], message: &str, partial: OnPartial<'_>) -> Result<Value> {
        if !e.to_string().contains("API Error: 400") {
            return Err(e);
        }
        tracing::warn!("{e:#}; retrying with thinking enabled");
        self.spawn(args, &[])?.ask(message, partial).await
    }

    /// One message in, the structured output out. `partial` sees the output's JSON text as it
    /// grows, if `args` contain `--include-partial-messages`.
    pub async fn ask(&self, args: &[String], message: &str, timeout: Duration, partial: OnPartial<'_>) -> Result<Value> {
        let warm = self.warm.lock().unwrap_or_else(|e| e.into_inner()).take();
        let run = async {
            if let Some((_, mut s)) = warm.filter(|(a, _)| a == args) {
                match s.ask(message, partial).await {
                    Err(e) if !s.got_result() => tracing::debug!("prepared claude session failed, starting another: {e:#}"),
                    Err(e) => return self.retry_thinking(e, args, message, partial).await,
                    r => return r,
                }
            }
            match self.spawn(args, NO_THINKING)?.ask(message, partial).await {
                Err(e) => self.retry_thinking(e, args, message, partial).await,
                r => r,
            }
        };
        let result = tokio::time::timeout(timeout, run).await.map_err(|_| anyhow!("claude timed out"))??;
        match &result["structured_output"] {
            Value::Null => bail!("claude returned no structured output: {}", result["result"].as_str().unwrap_or_default()),
            v => Ok(v.clone()),
        }
    }
}

/// The CLI's own thinking switches (MAX_THINKING_TOKENS, --thinking) have no effect on Haiku 5.5,
/// so the request body is overridden. The context edits have to go too: they require thinking.
const NO_THINKING: &[(&str, &str)] =
    &[("CLAUDE_CODE_EXTRA_BODY", r#"{"thinking":{"type":"disabled"},"context_management":{"edits":[]}}"#)];

/// Called with the incomplete JSON received so far.
pub type OnPartial<'a> = &'a mut (dyn FnMut(&str) + Send);

pub struct Session {
    _child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    stderr: Arc<Mutex<String>>,
    started: Instant,
    log: Vec<Value>,
}

impl Session {
    pub async fn send(&mut self, message: &str) -> Result<()> {
        self.started = Instant::now();
        let v = json!({"type": "user", "message": {"role": "user", "content": message}});
        self.stdin.write_all(format!("{v}\n").as_bytes()).await.context("writing to claude")?;
        self.stdin.flush().await.context("writing to claude")?;
        self.log.push(v);
        Ok(())
    }

    /// The `result` event that ends the current turn, or an error if the turn failed. Cancel safe.
    pub async fn result(&mut self) -> Result<Value> {
        self.result_streaming(&mut |_| ()).await
    }

    async fn result_streaming(&mut self, partial: OnPartial<'_>) -> Result<Value> {
        let mut json = String::new();
        while let Some(line) = self.lines.next_line().await? {
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            let kind = v["type"].as_str().unwrap_or_default();
            if kind == "stream_event" {
                let event = &v["event"];
                if event["type"] == "content_block_start" {
                    json.clear();
                } else if let Some(piece) = event["delta"]["partial_json"].as_str() {
                    json.push_str(piece);
                    partial(&json);
                }
                continue;
            }
            if matches!(kind, "assistant" | "user" | "result" | "rate_limit_event") || v["subtype"] == "init" {
                self.log.push(v.clone());
            }
            if kind != "result" {
                continue;
            }
            if v["is_error"] == true || v["subtype"] != "success" {
                let why = v["result"].as_str().map(str::to_string).filter(|s| !s.is_empty());
                let why = why.or_else(|| v["errors"].as_array().map(|e| json!(e).to_string()));
                bail!("claude: {}", why.unwrap_or_else(|| v["subtype"].to_string()));
            }
            return Ok(v);
        }
        // Let the stderr reader catch up with the exit.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let err = self.stderr.lock().unwrap_or_else(|e| e.into_inner()).trim().to_string();
        bail!("claude exited without an answer: {}", if err.is_empty() { "no error output" } else { &err })
    }

    async fn ask(&mut self, message: &str, partial: OnPartial<'_>) -> Result<Value> {
        self.send(message).await?;
        self.result_streaming(partial).await
    }

    fn got_result(&self) -> bool {
        self.log.iter().any(|v| v["type"] == "result")
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.log.is_empty() {
            return;
        }
        if let Some(t) = crate::trace::Trace::current() {
            t.numbered(
                "llm",
                &json!({
                    "backend": "subscription",
                    "elapsed_ms": self.started.elapsed().as_millis() as u64,
                    "events": self.log,
                    "stderr": *self.stderr.lock().unwrap_or_else(|e| e.into_inner()),
                }),
            );
        }
    }
}

/// CLI model name for an OpenRouter slug (`anthropic/claude-haiku-5.5` -> `claude-haiku-5-5`).
/// CLI names and aliases pass through.
pub fn cli_model(model: &str) -> Result<String> {
    let name = model.strip_prefix("anthropic/").unwrap_or(model);
    if name.contains('/') {
        bail!("model {model:?} is not available on a Claude subscription (use backend = \"api\")");
    }
    Ok(name.replace('.', "-"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names() {
        assert_eq!(cli_model("anthropic/claude-haiku-5.5").unwrap(), "claude-haiku-5-5");
        assert_eq!(cli_model("claude-opus-5-5").unwrap(), "claude-opus-5-5");
        assert_eq!(cli_model("opus").unwrap(), "opus");
        assert!(cli_model("openai/gpt-5").is_err());
    }
}
