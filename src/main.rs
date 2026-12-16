use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use cheapspr::audio;
use cheapspr::commands::{Command, DictCmd, HistoryCmd};
use cheapspr::config::{self, Backend, Config};
use cheapspr::daemon::{self, Mode, Request};
use cheapspr::desktop;
use cheapspr::engine::{http_client, Depth, DictationResult, Engine, WindowCtx};
use cheapspr::llm::claude_code::ClaudeCode;

#[derive(Parser)]
#[command(name = "cheapspr", version, about = "Context-aware dictation: ASR + phonetic dictionary + Claude correction")]
struct Cli {
    /// Config file (default ~/.config/cheapspr/config.toml)
    #[arg(long, global = true, env = "CHEAPSPR_CONFIG")]
    config: Option<PathBuf>,
    /// More logging (-v info, -vv debug)
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct PipelineOpts {
    /// Stop after this stage: asr | dict | full
    #[arg(long, default_value = "full")]
    stage: String,
    /// Print what each stage did (to stderr)
    #[arg(long)]
    explain: bool,
    /// Print the full result as JSON
    #[arg(long)]
    json: bool,
    /// Pretend the dictation targets this app (history context bucket)
    #[arg(long, default_value = "cli")]
    app_id: String,
    /// Window title given to the LLM as context
    #[arg(long, default_value = "")]
    title: String,
}

#[derive(Subcommand)]
enum Cmd {
    /// Transcribe audio files (wav/flac/ogg/mp3) through the pipeline
    Transcribe {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[command(flatten)]
        opts: PipelineOpts,
    },
    /// Run the text stages (dictionary + LLM) on given text, as if the ASR produced it
    Correct {
        text: String,
        #[command(flatten)]
        opts: PipelineOpts,
    },
    /// Record from the microphone until Enter (or Ctrl+C), then run the pipeline
    Listen {
        #[command(flatten)]
        opts: PipelineOpts,
        /// Paste the result into the focused window instead of printing it
        #[arg(long)]
        paste: bool,
    },
    /// Fix the latest (or --id) dictation with a comment (text, or --audio file)
    Fixup {
        comment: Option<String>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        id: Option<i64>,
        #[arg(long)]
        json: bool,
    },
    /// Run the background daemon (hotkey socket, tray, HTTP API)
    Daemon,
    /// Run only the OpenAI-compatible HTTP API
    Serve,
    /// Toggle recording in the running daemon (bind this to keys in niri)
    ///
    /// Right after text was inserted, `toggle dictate` can press Enter instead, see `[confirm]` in the config.
    Toggle {
        #[arg(value_enum, default_value = "dictate")]
        mode: ModeArg,
    },
    /// Cancel the current recording in the daemon
    Cancel,
    /// Show daemon status
    Status,
    /// Stop the daemon
    Quit,
    /// Manage the dictionary
    Dict {
        #[command(subcommand)]
        cmd: DictCmd,
    },
    /// Browse dictation history
    History {
        #[command(subcommand)]
        cmd: HistoryCmd,
    },
    /// Download models / runtime
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Configuration helpers
    Config {
        #[command(subcommand)]
        cmd: ConfigCmd,
    },
    /// Check the environment (tools, models, credentials)
    Doctor,
}

#[derive(clap::ValueEnum, Clone, Copy)]
enum ModeArg {
    Dictate,
    Fixup,
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Download Parakeet (int8) and ONNX Runtime
    Download,
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Write the default config file
    Init {
        #[arg(long)]
        force: bool,
    },
    /// Print the config file path
    Path,
    /// Print the effective configuration
    Show,
}

fn init_logging(verbose: u8, daemon: bool, cfg: &Config) {
    use tracing_subscriber::prelude::*;
    let default = match (verbose, daemon) {
        (0, false) => "warn",
        (0, true) | (1, _) => "info,cheapspr=info",
        _ => "debug,zbus=info,hyper=info,reqwest=info,h2=info,rustls=info",
    };
    let filter = tracing_subscriber::EnvFilter::try_from_env("CHEAPSPR_LOG").unwrap_or_else(|_| default.into());
    let stderr = tracing_subscriber::fmt::layer().with_writer(std::io::stderr).with_target(false).with_filter(filter);
    let file = cfg.debug.enabled.then(|| {
        let dir = cfg.debug_dir();
        std::fs::create_dir_all(&dir).ok()?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("cheapspr.log")).ok()?;
        let filter = tracing_subscriber::EnvFilter::try_new(&cfg.debug.log_filter).unwrap_or_else(|_| "info".into());
        Some(tracing_subscriber::fmt::layer().with_writer(std::sync::Mutex::new(f)).with_ansi(false).with_filter(filter))
    });
    // Fails when already set up: `dict edit` without a daemon runs two commands.
    let _ = tracing_subscriber::registry().with(stderr).with(file.flatten()).try_init();
}

fn cli_notifier() -> cheapspr::engine::Notifier {
    Arc::new(|t: &str, b: &str| eprintln!("» {t}: {b}"))
}

fn cli_ctx(opts: &PipelineOpts) -> WindowCtx {
    WindowCtx { window_id: None, app_id: opts.app_id.clone(), title: opts.title.clone(), bucket_override: None }
}

fn print_result(r: &DictationResult, opts: &PipelineOpts) -> Result<()> {
    if opts.json {
        println!("{}", serde_json::to_string_pretty(r)?);
        return Ok(());
    }
    if opts.explain {
        eprintln!("── ASR ({}): {}", r.asr_backend, r.raw);
        if r.annotation.spans.is_empty() {
            eprintln!("── dictionary: no candidates");
        }
        for s in &r.annotation.spans {
            eprintln!("── dictionary: \"{}\"", s.text);
            for c in &s.candidates {
                eprintln!(
                    "     → {} ({:.2}{}) /{}/ ~ /{}/  {}",
                    c.canonical,
                    c.score,
                    if c.exact { ", exact" } else { "" },
                    c.span_ipa,
                    c.form_ipa,
                    c.context
                );
            }
        }
        if r.annotation.forced_text != r.raw {
            eprintln!("── forced: {}", r.annotation.forced_text);
        }
        if let Some(c) = &r.correction {
            for ch in &c.changes {
                eprintln!("── LLM: {:?} → {:?} ({})", ch.from, ch.to, ch.reason);
            }
        }
        if let Some(e) = &r.llm_error {
            eprintln!("── LLM: {e}");
        }
        eprintln!("── timings: {}", r.timings);
        if let Some(d) = &r.debug_dir {
            eprintln!("── debug: {}", d.display());
        }
    } else if let Some(e) = &r.llm_error {
        eprintln!("warning: {e}");
    }
    println!("{}", r.final_text);
    Ok(())
}

async fn record_until_enter(cfg: &Config) -> Result<audio::Audio> {
    let rec = cheapspr::recorder::Recording::start(&cfg.recorder).await?;
    eprintln!("● Recording… press Enter to stop (Ctrl+C to cancel)");
    let enter = tokio::task::spawn_blocking(|| {
        let mut s = String::new();
        let _ = std::io::stdin().lock().read_line(&mut s);
    });
    tokio::select! {
        _ = enter => {}
        _ = tokio::signal::ctrl_c() => {
            rec.cancel().await;
            bail!("cancelled");
        }
    }
    rec.stop().await
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Hotkey commands: one request over the socket. Skip the runtime, logging and trace pruning.
    if let Some(req) = daemon_request(&cli.cmd) {
        let cfg = Config::load(cli.config.as_deref())?;
        return daemon_cmd(&cfg, req);
    }
    match cli.cmd {
        Cmd::Dict { cmd } => return dict_cmd(&DataClient::new(cli.config, cli.verbose)?, cmd),
        Cmd::History { cmd } => return print(&DataClient::new(cli.config, cli.verbose)?.run(Command::History(cmd))?),
        _ => {}
    }
    tokio::runtime::Runtime::new()?.block_on(run(cli))
}

/// Runs dictionary and history commands in the daemon, or here when it does not serve our database.
struct DataClient {
    cfg: Config,
    custom_config: bool,
    verbose: u8,
}

impl DataClient {
    fn new(config: Option<PathBuf>, verbose: u8) -> Result<DataClient> {
        Ok(DataClient { cfg: Config::load(config.as_deref())?, custom_config: config.is_some(), verbose })
    }

    fn run(&self, cmd: Command) -> Result<String> {
        // `--config` is how matcher settings are tried out, and the daemon has its own.
        let here = self.custom_config && matches!(&cmd, Command::Dict(c) if c.uses_matcher());
        if !here {
            if let Some(out) = daemon::run_command(&self.cfg, &cmd)? {
                return Ok(out);
            }
        }
        init_logging(self.verbose, false, &self.cfg);
        let rt = tokio::runtime::Runtime::new()?;
        let _guard = rt.enter();
        cmd.run(&*Engine::new(self.cfg.clone(), cli_notifier())?)
    }
}

fn print(text: &str) -> Result<()> {
    match std::io::stdout().write_all(text.as_bytes()) {
        // the reader had enough, e.g. `| head`
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        r => Ok(r?),
    }
}

fn dict_cmd(client: &DataClient, mut cmd: DictCmd) -> Result<()> {
    if let DictCmd::Import { file, text } = &mut cmd {
        *text = std::fs::read_to_string(&*file).with_context(|| format!("reading {}", file.display()))?;
    }
    match cmd {
        DictCmd::Edit => edit_dictionary(client),
        DictCmd::Export { file: Some(f) } => {
            let text = client.run(Command::Dict(DictCmd::Export { file: None }))?;
            std::fs::write(&f, text).with_context(|| format!("writing {}", f.display()))
        }
        cmd => print(&client.run(Command::Dict(cmd))?),
    }
}

fn edit_dictionary(client: &DataClient) -> Result<()> {
    let base = client.run(Command::Dict(DictCmd::Export { file: None }))?;
    let path = client.cfg.db_path().with_file_name(format!("dictionary-edit-{}.toml", std::process::id()));
    std::fs::write(&path, &base)?;
    let var = |name| std::env::var(name).ok().filter(|v| !v.is_empty());
    let editor = var("VISUAL").or_else(|| var("EDITOR")).unwrap_or_else(|| "vi".into());
    let edit = || -> Result<String> {
        let status = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("{editor} \"$1\""))
            .arg("sh")
            .arg(&path)
            .status()
            .context("starting editor")?;
        if !status.success() {
            bail!("editor exited with {status}");
        }
        let text = std::fs::read_to_string(&path)?;
        if text == base {
            return Ok("no changes\n".into());
        }
        client.run(Command::Dict(DictCmd::Apply { base: base.clone(), text }))
    };
    let out = edit().with_context(|| format!("nothing was changed; your edits are in {}", path.display()))?;
    std::fs::remove_file(&path).ok();
    print(&out)
}

fn daemon_request(cmd: &Cmd) -> Option<Request> {
    Some(match cmd {
        Cmd::Toggle { mode: ModeArg::Dictate } => Request::Toggle { mode: Mode::Dictate },
        Cmd::Toggle { mode: ModeArg::Fixup } => Request::Toggle { mode: Mode::Fixup },
        Cmd::Cancel => Request::Cancel,
        Cmd::Status => Request::Status,
        Cmd::Quit => Request::Quit,
        _ => return None,
    })
}

fn daemon_cmd(cfg: &Config, req: Request) -> Result<()> {
    let is_toggle = matches!(req, Request::Toggle { .. });
    let is_status = matches!(req, Request::Status);
    let r = daemon::send(cfg, &req)?;
    if is_toggle && !r.ok {
        desktop::notify("cheapspr", &r.message);
        bail!("{}", r.message);
    }
    if is_status {
        println!("{}", serde_json::to_string(&r.state)?);
    } else {
        println!("{}", r.message);
    }
    Ok(())
}

async fn run(cli: Cli) -> Result<()> {
    let is_daemon = matches!(cli.cmd, Cmd::Daemon | Cmd::Serve);
    let cfg = Config::load(cli.config.as_deref())?;
    init_logging(cli.verbose, is_daemon, &cfg);
    cheapspr::trace::prune(&cfg);

    match cli.cmd {
        Cmd::Transcribe { files, opts } => {
            let engine = Engine::new(cfg, cli_notifier())?;
            for file in files {
                let a = tokio::task::spawn_blocking(move || audio::decode_file(&file)).await??;
                let r = engine.dictate_audio(&a, &cli_ctx(&opts), "cli", Depth::parse(&opts.stage)).await?;
                print_result(&r, &opts)?;
            }
        }
        Cmd::Correct { text, opts } => {
            let engine = Engine::new(cfg, cli_notifier())?;
            let r = engine
                .process_text(&text, &cli_ctx(&opts), "cli", Depth::parse(&opts.stage), 0.0, "text", serde_json::json!({}))
                .await?;
            print_result(&r, &opts)?;
        }
        Cmd::Listen { opts, paste } => {
            let engine = Engine::new(cfg.clone(), cli_notifier())?;
            let preload = {
                let e = engine.clone();
                tokio::spawn(async move { e.preload().await })
            };
            let a = record_until_enter(&cfg).await?;
            let stopped = std::time::Instant::now();
            preload.await??;
            let mut ctx = cli_ctx(&opts);
            if paste {
                ctx = desktop::focused_window(&cfg).await;
            }
            let r = engine.dictate_audio(&a, &ctx, "cli", Depth::parse(&opts.stage)).await?;
            if paste {
                desktop::deliver(&cfg, &ctx, &r.final_text, 0, stopped).await?;
                engine.record_inserted(r.id, &r.final_text);
            } else {
                print_result(&r, &opts)?;
            }
        }
        Cmd::Fixup { comment, audio: audio_file, id, json } => {
            let daemon_cfg = cfg.clone();
            let engine = Engine::new(cfg, cli_notifier())?;
            let ctx = WindowCtx::default();
            let r = match (comment, audio_file) {
                (Some(c), _) => engine.fixup_text(&c, &ctx, id).await?,
                (None, Some(f)) => {
                    let a = tokio::task::spawn_blocking(move || audio::decode_file(&f)).await??;
                    engine.fixup_audio(&a, &ctx, id).await?
                }
                (None, None) => bail!("give a comment text or --audio FILE"),
            };
            // It may have taught the dictionary something that a running daemon does not know yet.
            let _ = daemon::send(&daemon_cfg, &Request::Reload);
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                eprintln!("── before: {}", r.previous_inserted.trim_end());
                eprintln!("── comment: {}", r.comment_raw);
                for t in &r.outcome.tool_calls {
                    eprintln!("── tool: {}", t.chars().take(160).collect::<String>());
                }
                if !r.outcome.explanation.is_empty() {
                    eprintln!("── why: {}", r.outcome.explanation);
                }
                if let Some(d) = &r.debug_dir {
                    eprintln!("── debug: {}", d.display());
                }
                println!("{}", r.text);
            }
        }
        Cmd::Daemon => daemon::run(cfg).await?,
        Cmd::Serve => {
            let engine = Engine::new(cfg, cli_notifier())?;
            let e = engine.clone();
            tokio::spawn(async move {
                if let Err(err) = e.preload().await {
                    tracing::error!("loading ASR model: {err:#}");
                }
            });
            cheapspr::server::serve(engine).await?;
        }
        Cmd::Toggle { .. } | Cmd::Cancel | Cmd::Quit | Cmd::Status | Cmd::Dict { .. } | Cmd::History { .. } => unreachable!("handled in main"),
        Cmd::Models { cmd: ModelsCmd::Download } => {
            let http = http_client();
            cheapspr::models::download_onnxruntime(&http).await?;
            cheapspr::models::download_parakeet(&cfg, &http).await?;
            eprintln!("Done. Try: cheapspr transcribe some.wav --explain");
        }
        Cmd::Config { cmd } => match cmd {
            ConfigCmd::Init { force } => {
                let p = cli.config.clone().unwrap_or_else(config::default_config_path);
                if p.exists() && !force {
                    bail!("{} exists (use --force to overwrite)", p.display());
                }
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                std::fs::write(&p, config::DEFAULT_CONFIG_TOML)?;
                println!("wrote {}", p.display());
            }
            ConfigCmd::Path => println!("{}", cli.config.clone().unwrap_or_else(config::default_config_path).display()),
            ConfigCmd::Show => println!("{}", toml::to_string_pretty(&cfg)?),
        },
        Cmd::Doctor => doctor(&cfg).await,
    }
    Ok(())
}

async fn doctor(cfg: &Config) {
    let ok = |b: bool| if b { "✓" } else { "✗" };
    println!("config:      {}", config::default_config_path().display());
    println!("data:        {}", config::data_dir().display());
    let model = cfg.parakeet_model_dir();
    let model_ok = model.join("encoder-model.int8.onnx").exists() || model.join("encoder-model.onnx").exists();
    println!("{} parakeet model: {}", ok(model_ok), model.display());
    let ort = cfg.onnxruntime_path();
    println!(
        "{} onnxruntime: {}",
        ok(ort.as_ref().map(|p| p.exists()).unwrap_or(false)),
        ort.map(|p| p.display().to_string()).unwrap_or_else(|| "system search path".into())
    );
    let stages = [("correct", cfg.llm.correct.backend), ("fixup", cfg.llm.fixup.backend)];
    let users = |b: Backend| stages.iter().filter(|s| s.1 == b).map(|s| s.0).collect::<Vec<_>>().join(", ");
    let api = users(Backend::Api);
    if !api.is_empty() {
        let key = cfg.llm_key().is_some();
        println!("{} openrouter key: {} (used by: {api})", ok(key), if key { "set" } else { "missing" });
    }
    let sub = users(Backend::Subscription);
    if !sub.is_empty() {
        let claude = ClaudeCode::new(&cfg.llm.claude_code, config::data_dir().join("claude-code"));
        let (good, text) = match claude.login().await {
            Ok(plan) => (true, plan),
            Err(e) => (false, format!("{e:#}")),
        };
        println!("{} claude subscription: {text} (used by: {sub})", ok(good));
    }
    let tools: &[(&str, &str)] = &[
        ("niri", "focused-window context"),
        ("wtype", "key injection (or ydotool)"),
        ("ydotool", "fallback key injection"),
        ("wl-copy", "clipboard (wl-clipboard)"),
        ("wl-paste", "clipboard restore"),
        ("pw-record", "microphone (or parecord/arecord)"),
        ("notify-send", "notifications (libnotify)"),
        ("espeak-ng", "better English G2P for unknown words (optional)"),
        ("xdg-open", "tray: open files"),
    ];
    for (t, what) in tools {
        println!("{} {:<12} {what}", ok(desktop::which(t)), t);
    }
    println!(
        "{} wayland session: {}",
        ok(std::env::var_os("WAYLAND_DISPLAY").is_some()),
        std::env::var("WAYLAND_DISPLAY").unwrap_or_default()
    );
    if !std::io::stdout().is_terminal() {
        return;
    }
    println!("\nniri binding example (~/.config/niri/config.kdl):\n  binds {{\n      Mod+Space {{ spawn \"cheapspr\" \"toggle\" \"dictate\"; }}\n      Mod+Shift+Space {{ spawn \"cheapspr\" \"toggle\" \"fixup\"; }}\n  }}");
}
