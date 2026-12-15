//! Fixup pipeline: Claude Opus agent that corrects the previous dictation based on a spoken comment,
//! researching terms in dictation history, the dictionary and on the web, and teaching the dictionary.

use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::esc;
use super::claude_code::{cli_model, ClaudeCode};
use super::openrouter::{response_text, OpenRouter};
use super::Llm;
use crate::config::{Backend, FixupConfig};

const SYSTEM_PROMPT: &str = r#"You correct a dictation that the user has just inserted into an application with a speech-to-text tool. The user dictates in Polish, English, or a mix (Polish sentences with English technical terms, project names and colleagues' names). After the dictation was inserted, the user pressed a "fixup" key and spoke a comment about it: typically pointing out a misrecognized word or name ("nie Thomas, tylko Tomasz — kolega z VPN"), giving the right spelling, saying what a term refers to ("to nazwa projektu, sprawdź"), or asking for a small edit. The comment was transcribed by the same speech recognizer, so it can contain the same kinds of recognition errors; interpret it charitably.

Your output replaces the inserted text, so it must be the complete corrected dictation.

Tools:
- search_history: the user's earlier dictations (full-text or sounds-like search). Use it to see how a term was written before and which projects, people and topics come up.
- query_dictionary: the user's personal dictionary (canonical spelling, known mishearings, notes). Supports text and sounds-like queries.
- web_search: look up public names — projects, products, libraries, companies, people — when the comment or context points to something whose spelling you are unsure of. Misheard words are very often project or product names.
- upsert_term: teach the dictionary so the term is recognized correctly next time: canonical spelling, the misheard forms as sounds_like, and a short context note (what it is, who or what it relates to). Only teach terms you have actually established. Extend an existing term (same canonical) instead of creating a near-duplicate. Do not teach ordinary words.
- submit_correction: call exactly once at the end with the full corrected dictation.

Rules:
- Apply what the comment asks. Apart from that, keep the dictation's wording, language mix, punctuation style and line breaks; do not translate, rephrase or "improve" it.
- If the comment asks for an edit (remove a sentence, more formal, add a word), do exactly that.
- If the comment reveals a misrecognized term, fix every occurrence of it in the dictation.
- Never include the comment itself in the corrected text.
- Be efficient: research only what is needed to be confident, then submit."#;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UpsertInput {
    pub canonical: String,
    #[serde(default)]
    pub sounds_like: Vec<String>,
    #[serde(default)]
    pub context: String,
    #[serde(default)]
    pub langs: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Tool implementations supplied by the engine.
pub trait Toolbox: Send + Sync {
    fn search_history(&self, query: &str, mode: &str, limit: usize) -> Result<Value>;
    fn query_dictionary(&self, query: &str, mode: &str, limit: usize) -> Result<Value>;
    fn upsert_term(&self, input: UpsertInput) -> Result<Value>;
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct FixupOutcome {
    pub text: String,
    pub explanation: String,
    pub learned: Vec<UpsertInput>,
    pub tool_calls: Vec<String>,
    pub turns: usize,
}

pub struct FixupInput<'a> {
    pub app_id: &'a str,
    pub window_title: &'a str,
    pub recent: &'a [String],
    pub previous_raw: &'a str,
    pub previous_final: &'a str,
    pub previous_candidates: &'a str,
    pub comment_raw: &'a str,
    pub comment_candidates: &'a str,
}

fn tools(cfg: &FixupConfig) -> Vec<Value> {
    let mut t = vec![
        json!({
            "name": "search_history",
            "description": "Search the user's previous dictations. mode \"text\" = full-text keyword search; mode \"sounds_like\" = phonetic search (finds places where something that sounds like the query was said, across Polish/English spellings). Returns id, time, app, raw ASR text and final text.",
            "strict": true,
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "mode": {"type": "string", "enum": ["text", "sounds_like"]},
                    "limit": {"type": "integer"}
                },
                "required": ["query", "mode", "limit"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "query_dictionary",
            "description": "Look up the user's dictionary. mode \"text\" matches canonical spelling, variants, notes and tags (empty query lists the most used terms); mode \"sounds_like\" finds terms that sound like the query.",
            "strict": true,
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "mode": {"type": "string", "enum": ["text", "sounds_like"]},
                    "limit": {"type": "integer"}
                },
                "required": ["query", "mode", "limit"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "submit_correction",
            "description": "Submit the complete corrected dictation (it replaces the inserted text). Call exactly once, last.",
            "strict": true,
            "input_schema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The full corrected dictation."},
                    "explanation": {"type": "string", "description": "One short sentence: what was changed and why."}
                },
                "required": ["text", "explanation"],
                "additionalProperties": false
            }
        }),
    ];
    if cfg.auto_learn {
        t.push(json!({
            "name": "upsert_term",
            "description": "Add a term to the user's dictionary, or extend the existing term with the same canonical spelling (variants are merged, the note is replaced if you give one).",
            "strict": true,
            "input_schema": {
                "type": "object",
                "properties": {
                    "canonical": {"type": "string", "description": "Correct spelling."},
                    "sounds_like": {"type": "array", "items": {"type": "string"}, "description": "How the recognizer misheard it, e.g. [\"wu pe en\", \"VBN\"]."},
                    "context": {"type": "string", "description": "What it is / who it relates to. Empty keeps the existing note."},
                    "langs": {"type": "array", "items": {"type": "string", "enum": ["pl", "en"]}, "description": "Languages it is pronounced in; empty = both."},
                    "tags": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["canonical", "sounds_like", "context", "langs", "tags"],
                "additionalProperties": false
            }
        }));
    }
    if cfg.web_search {
        // OpenRouter server tool; on Anthropic models it runs Anthropic's native web search.
        t.push(json!({"type": "openrouter:web_search", "parameters": {"max_uses": cfg.web_search_max_uses}}));
    }
    t
}

fn build_user_message(i: &FixupInput) -> String {
    let mut m = String::new();
    m.push_str(&format!("<application app_id=\"{}\" title=\"{}\"/>\n\n", esc(i.app_id), esc(i.window_title)));
    m.push_str("<recent_dictations_before>\n");
    if i.recent.is_empty() {
        m.push_str("(none)\n");
    }
    for (n, r) in i.recent.iter().enumerate() {
        m.push_str(&format!("{}. {}\n", n + 1, esc(r)));
    }
    m.push_str("</recent_dictations_before>\n\n<previous_dictation>\n");
    m.push_str(&format!("<raw_asr>{}</raw_asr>\n", esc(i.previous_raw)));
    if !i.previous_candidates.is_empty() {
        m.push_str(&format!("<dictionary_candidates>\n{}\n</dictionary_candidates>\n", i.previous_candidates));
    }
    m.push_str(&format!("<inserted_text>{}</inserted_text>\n</previous_dictation>\n\n", esc(i.previous_final)));
    m.push_str(&format!("<spoken_comment raw_asr=\"true\">{}</spoken_comment>\n", esc(i.comment_raw)));
    if !i.comment_candidates.is_empty() {
        m.push_str(&format!("<comment_dictionary_candidates>\n{}\n</comment_dictionary_candidates>\n", i.comment_candidates));
    }
    m.push_str("\nCorrect the previous dictation according to the comment, then call submit_correction.");
    m
}

/// Executes tool calls and collects what the agent did.
struct ToolRunner<'a> {
    cfg: &'a FixupConfig,
    tb: &'a dyn Toolbox,
    outcome: FixupOutcome,
    submitted: bool,
}

impl ToolRunner<'_> {
    /// Returns the output text and whether it is an error.
    fn call(&mut self, name: &str, args: &Value) -> (String, bool) {
        self.outcome.tool_calls.push(format!("{name}({args})"));
        match self.execute(name, args) {
            Ok(v) => (v.to_string(), false),
            Err(e) => (format!("error: {e:#}"), true),
        }
    }

    fn execute(&mut self, name: &str, args: &Value) -> Result<Value> {
        let query = args["query"].as_str().unwrap_or_default();
        let mode = args["mode"].as_str().unwrap_or("text");
        let limit = |default: u64, max: u64| args["limit"].as_u64().unwrap_or(default).clamp(1, max) as usize;
        match name {
            "submit_correction" => {
                let text = args["text"].as_str().ok_or_else(|| anyhow!("text is missing"))?;
                self.outcome.text = text.to_string();
                self.outcome.explanation = args["explanation"].as_str().unwrap_or_default().to_string();
                self.submitted = true;
                Ok(json!({"ok": true}))
            }
            "search_history" => self.tb.search_history(query, mode, limit(10, 30)),
            "query_dictionary" => self.tb.query_dictionary(query, mode, limit(20, 50)),
            "upsert_term" if self.cfg.auto_learn => {
                let u: UpsertInput = serde_json::from_value(args.clone()).map_err(|e| anyhow!("invalid input: {e}"))?;
                let r = self.tb.upsert_term(u.clone())?;
                self.outcome.learned.push(u);
                Ok(r)
            }
            other => Err(anyhow!("unknown tool {other}")),
        }
    }
}

const NUDGE: &str = "Call submit_correction with the complete corrected dictation now.";

pub async fn run(llm: &Llm, cfg: &FixupConfig, input: &FixupInput<'_>, tb: &dyn Toolbox) -> Result<FixupOutcome> {
    let mut system = SYSTEM_PROMPT.to_string();
    if !cfg.extra_instructions.trim().is_empty() {
        system.push_str("\n\nAdditional instructions from the user:\n");
        system.push_str(cfg.extra_instructions.trim());
    }
    let runner = ToolRunner { cfg, tb, outcome: FixupOutcome::default(), submitted: false };
    let message = build_user_message(input);
    let deadline = Duration::from_secs(cfg.timeout_secs.max(20));
    match cfg.backend {
        Backend::Api => run_api(&llm.api, system, message, deadline, runner).await,
        Backend::Subscription => tokio::time::timeout(deadline, run_claude(&llm.claude, system, message, runner))
            .await
            .map_err(|_| anyhow!("fixup timed out"))?,
    }
}

async fn run_claude(claude: &ClaudeCode, mut system: String, message: String, mut runner: ToolRunner<'_>) -> Result<FixupOutcome> {
    let cfg = runner.cfg;
    let tools: Vec<Value> = tools(cfg).into_iter().filter(|t| t["input_schema"].is_object()).collect();
    let mut srv = super::mcp::serve(&tools).await?;
    let mut allowed = "mcp__cheapspr".to_string();
    system.push_str("\n\nIn this session the custom tools are named with the prefix mcp__cheapspr__");
    if cfg.web_search {
        allowed.push_str(",WebSearch");
        system.push_str(&format!(", and web_search is named WebSearch (use it at most {} times)", cfg.web_search_max_uses));
    }
    system.push('.');
    // The token goes through the environment because other users can read command lines.
    let mcp = json!({"mcpServers": {"cheapspr": {
        "type": "http", "url": srv.url, "headers": {"Authorization": "Bearer ${CHEAPSPR_MCP_TOKEN}"}
    }}});
    let mut args: Vec<String> = [
        "--model",
        &cli_model(&cfg.model)?,
        "--effort",
        &cfg.effort,
        "--tools",
        if cfg.web_search { "WebSearch" } else { "" },
        "--allowedTools",
        &allowed,
        "--max-turns",
        &cfg.max_turns.max(2).to_string(),
        "--system-prompt",
        &system,
        "--mcp-config",
        &mcp.to_string(),
    ]
    .map(str::to_string)
    .to_vec();
    if !cfg.fallback_models.is_empty() {
        let models = cfg.fallback_models.iter().map(|m| cli_model(m)).collect::<Result<Vec<_>>>()?;
        args.extend(["--fallback-model".to_string(), models.join(",")]);
    }
    let env = [("CHEAPSPR_MCP_TOKEN", srv.token.as_str()), ("ENABLE_TOOL_SEARCH", "false")];
    let mut session = claude.spawn(&args, &env)?;
    session.send(&message).await?;
    let mut nudged = false;
    loop {
        tokio::select! {
            Some(call) = srv.calls.recv() => {
                let _ = call.reply.send(runner.call(&call.name, &call.args));
            }
            r = session.result(), if !runner.submitted => {
                let r = r?;
                runner.outcome.turns += r["num_turns"].as_u64().unwrap_or(1) as usize;
                if nudged {
                    let t = r["result"].as_str().unwrap_or_default();
                    bail!("the model finished without submitting a correction: {}", t.chars().take(300).collect::<String>());
                }
                nudged = true;
                session.send(NUDGE).await?;
            }
            // Tools called in the same turn as submit_correction (e.g. upsert_term) may still arrive.
            _ = tokio::time::sleep(Duration::from_millis(300)), if runner.submitted => return Ok(runner.outcome),
        }
    }
}

async fn run_api(
    client: &OpenRouter,
    system: String,
    message: String,
    deadline: Duration,
    mut runner: ToolRunner<'_>,
) -> Result<FixupOutcome> {
    let started = Instant::now();
    let cfg = runner.cfg;
    let tools = tools(cfg);
    let mut messages: Vec<Value> = vec![json!({"role": "user", "content": message})];
    let mut nudged = false;

    for turn in 1..=cfg.max_turns.max(2) {
        runner.outcome.turns = turn;
        let remaining = deadline.checked_sub(started.elapsed()).ok_or_else(|| anyhow!("fixup timed out"))?;
        let mut body = json!({
            "model": cfg.model,
            "max_tokens": 16000,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": cfg.effort},
            "system": system,
            "tools": tools,
            "tool_choice": {"type": "auto"},
            "messages": messages,
        });
        if !cfg.fallback_models.is_empty() {
            body["fallbacks"] = cfg.fallback_models.iter().map(|m| json!({"model": m})).collect();
        }
        let resp = client.messages(&body, remaining).await?;
        let content = resp["content"].clone();
        let stop = resp["stop_reason"].as_str().unwrap_or("").to_string();
        // Append the assistant turn unchanged (thinking blocks must be passed back as-is).
        messages.push(json!({"role": "assistant", "content": content}));

        match stop.as_str() {
            "refusal" => bail!("the model declined the fixup request"),
            "pause_turn" => continue,
            "tool_use" => {
                let mut results = Vec::new();
                for block in content.as_array().into_iter().flatten() {
                    if block["type"] != "tool_use" {
                        continue;
                    }
                    let id = block["id"].as_str().unwrap_or_default().to_string();
                    let name = block["name"].as_str().unwrap_or_default();
                    let (content, is_error) = runner.call(name, &block["input"]);
                    results.push(json!({"type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error}));
                }
                if runner.submitted {
                    return Ok(runner.outcome);
                }
                if results.is_empty() {
                    bail!("model stopped for tool use without a tool call");
                }
                messages.push(json!({"role": "user", "content": results}));
            }
            "end_turn" | "stop_sequence" => {
                if nudged {
                    let t = response_text(&resp);
                    bail!("the model finished without submitting a correction: {}", t.chars().take(300).collect::<String>());
                }
                nudged = true;
                messages.push(json!({"role": "user", "content": NUDGE}));
            }
            "max_tokens" => bail!("fixup response hit max_tokens"),
            other => bail!("unexpected stop_reason {other:?}"),
        }
    }
    bail!("fixup did not finish within {} turns", cfg.max_turns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_respect_config() {
        let mut cfg = FixupConfig::default();
        let names: Vec<String> = tools(&cfg).iter().map(|t| t["name"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&"upsert_term".to_string()));
        assert!(tools(&cfg).iter().any(|t| t["type"] == "openrouter:web_search"));
        cfg.auto_learn = false;
        cfg.web_search = false;
        let names: Vec<String> = tools(&cfg).iter().map(|t| t["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, vec!["search_history", "query_dictionary", "submit_correction"]);
    }

    #[test]
    fn message_has_comment_and_previous() {
        let m = build_user_message(&FixupInput {
            app_id: "slack",
            window_title: "general",
            recent: &[],
            previous_raw: "spotkanie z thomasem",
            previous_final: "Spotkanie z Thomasem.",
            previous_candidates: "",
            comment_raw: "nie thomas tylko tomasz",
            comment_candidates: "",
        });
        assert!(m.contains("<inserted_text>Spotkanie z Thomasem.</inserted_text>"));
        assert!(m.contains("nie thomas tylko tomasz"));
    }
}
