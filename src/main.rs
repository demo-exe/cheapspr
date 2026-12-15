use std::io::{BufRead, IsTerminal};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};

use cheapspr::audio;
use cheapspr::config::{self, Backend, Config};
use cheapspr::daemon::{self, Mode, Request};
use cheapspr::db::Term;
use cheapspr::desktop;
use cheapspr::dict;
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
    /// Transcribe an audio file (wav/flac/ogg/mp3) through the pipeline
    Transcribe {
        file: PathBuf,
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
enum DictCmd {
    /// Add or update a term
    Add {
        canonical: String,
        /// Known mishearing / alternative pronunciation (repeatable)
        #[arg(short = 'l', long = "like")]
        like: Vec<String>,
        /// What the term means (the LLM uses this to judge)
        #[arg(short, long, default_value = "")]
        context: String,
        /// Languages: pl, en (repeatable; default both)
        #[arg(long = "lang")]
        langs: Vec<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        /// Always replace strong matches without asking the LLM
        #[arg(long)]
        force: bool,
    },
    /// Remove a term (by canonical spelling or id)
    Rm { term: String },
    /// List terms
    List {
        #[arg(long)]
        json: bool,
    },
    /// Search terms by text, or by sound with --sounds-like
    Search {
        query: String,
        #[arg(short, long)]
        sounds_like: bool,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Show which spans of a text sound like dictionary terms (stage 2 only)
    Match { text: String },
    /// Show the phonetic readings of a word or phrase
    Phonemes { text: String },
    /// Merge terms from a TOML file
    Import { file: PathBuf },
    /// Write the dictionary as TOML (stdout or file)
    Export { file: Option<PathBuf> },
    /// Open the dictionary in $EDITOR and apply changes
    Edit,
    /// Apply edits from the dictionary TOML view
    Sync,
    /// Show the change log
    Log {
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Undo one change-log entry
    Revert { log_id: i64 },
}

#[derive(Subcommand)]
enum HistoryCmd {
    /// Most recent dictations
    List {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Full-text search (or --sounds-like phonetic search)
    Search {
        query: String,
        #[arg(short, long)]
        sounds_like: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Show one dictation in full
    Show { id: i64 },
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
    tracing_subscriber::registry().with(stderr).with(file.flatten()).init();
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

fn find_term(engine: &Engine, key: &str) -> Result<Term> {
    let t = engine.with_db(|db| match key.parse::<i64>() {
        Ok(id) => db.term(id),
        Err(_) => db.term_by_canonical(key),
    })?;
    t.ok_or_else(|| anyhow!("no term {key:?}"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Hotkey commands: one request over the socket. Skip the runtime, logging and trace pruning.
    if let Some(req) = daemon_request(&cli.cmd) {
        let cfg = Config::load(cli.config.as_deref())?;
        return daemon_cmd(&cfg, req);
    }
    tokio::runtime::Runtime::new()?.block_on(run(cli))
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
        Cmd::Transcribe { file, opts } => {
            let engine = Engine::new(cfg, cli_notifier())?;
            let a = tokio::task::spawn_blocking(move || audio::decode_file(&file)).await??;
            let r = engine.dictate_audio(&a, &cli_ctx(&opts), "cli", Depth::parse(&opts.stage)).await?;
            print_result(&r, &opts)?;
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
        Cmd::Toggle { .. } | Cmd::Cancel | Cmd::Quit | Cmd::Status => unreachable!("handled in main"),
        Cmd::Dict { cmd } => dict_cmd(cfg, cmd).await?,
        Cmd::History { cmd } => history_cmd(cfg, cmd)?,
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

async fn dict_cmd(cfg: Config, cmd: DictCmd) -> Result<()> {
    let engine = Engine::new(cfg.clone(), cli_notifier())?;
    match cmd {
        DictCmd::Add { canonical, like, context, langs, tags, force } => {
            let mut t = engine.with_db(|db| db.term_by_canonical(&canonical))?.unwrap_or_else(|| Term::new(&canonical));
            for l in like {
                if !t.sounds_like.iter().any(|x| x.eq_ignore_ascii_case(&l)) {
                    t.sounds_like.push(l);
                }
            }
            if !context.is_empty() {
                t.context = context;
            }
            if !langs.is_empty() {
                t.langs = langs;
            }
            for tag in tags {
                if !t.tags.contains(&tag) {
                    t.tags.push(tag);
                }
            }
            if force {
                t.force = true;
            }
            let (t, changed) = engine.save_term(t, "user", None)?;
            println!("{} #{} {}", if changed { "saved" } else { "unchanged" }, t.id, t.canonical);
            notify_daemon(&cfg);
        }
        DictCmd::Rm { term } => {
            let t = find_term(&engine, &term)?;
            engine.delete_term(t.id, "user")?;
            println!("removed #{} {}", t.id, t.canonical);
            notify_daemon(&cfg);
        }
        DictCmd::List { json } => {
            let terms = engine.with_db(|db| db.terms())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&terms)?);
            } else {
                for t in terms {
                    let like = if t.sounds_like.is_empty() { String::new() } else { format!(" ~ {}", t.sounds_like.join(", ")) };
                    println!("#{:<4} {}{}  — {}", t.id, t.canonical, like, t.context);
                }
            }
        }
        DictCmd::Search { query, sounds_like, limit } => {
            if sounds_like {
                for (t, s, form) in engine.with_dict(|d| d.sounds_like(&query, limit)) {
                    println!("{s:.2}  {} (via {form})  — {}", t.canonical, t.context);
                }
            } else {
                for t in engine.with_dict(|d| d.text_search(&query, limit)) {
                    println!("#{:<4} {}  — {}", t.id, t.canonical, t.context);
                }
            }
        }
        DictCmd::Match { text } => {
            let ann = engine.with_dict(|d| d.annotate(&text));
            println!("{}", serde_json::to_string_pretty(&ann)?);
        }
        DictCmd::Phonemes { text } => {
            let g2p = engine.with_dict(|d| d.g2p().clone());
            for r in cheapspr_phonetics::phrase_readings(g2p.as_ref(), &text, &[]) {
                println!("{:?}\t{:?}\t/{}/", r.lang, r.source, r.phones);
            }
        }
        DictCmd::Import { file } => {
            let rep = engine.with_db(|db| dict::import_toml(db, &file, "import"))?;
            engine.reload_dictionary()?;
            engine.write_toml_view();
            println!("{rep}");
            notify_daemon(&cfg);
        }
        DictCmd::Export { file } => {
            let text = engine.with_db(|db| dict::export_toml(&db.terms()?))?;
            match file {
                Some(f) => std::fs::write(&f, text)?,
                None => print!("{text}"),
            }
        }
        DictCmd::Edit => {
            engine.write_toml_view();
            let path = cfg.dictionary_toml_path();
            let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).unwrap_or_else(|_| "vi".into());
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
            let rep = engine.with_db(|db| dict::sync_toml(db, &path))?;
            engine.write_toml_view();
            println!("{rep}");
            notify_daemon(&cfg);
        }
        DictCmd::Sync => {
            let rep = engine.with_db(|db| dict::sync_toml(db, &cfg.dictionary_toml_path()))?;
            engine.write_toml_view();
            println!("{rep}");
            notify_daemon(&cfg);
        }
        DictCmd::Log { limit } => {
            for e in engine.with_db(|db| db.term_log(limit))? {
                let name = e.after.as_ref().or(e.before.as_ref()).map(|t| t.canonical.clone()).unwrap_or_default();
                let detail = match (&e.before, &e.after) {
                    (Some(b), Some(a)) => describe_diff(b, a),
                    _ => String::new(),
                };
                println!(
                    "#{:<5} {}  {:<7} {:<6} {}{}{}",
                    e.id,
                    &e.at[..19.min(e.at.len())],
                    e.action,
                    e.actor,
                    name,
                    detail,
                    e.dictation_id.map(|d| format!("  (dictation #{d})")).unwrap_or_default()
                );
            }
        }
        DictCmd::Revert { log_id } => {
            let msg = engine.with_db(|db| db.revert_log(log_id))?;
            engine.reload_dictionary()?;
            engine.write_toml_view();
            println!("{msg}");
            notify_daemon(&cfg);
        }
    }
    Ok(())
}

fn describe_diff(b: &Term, a: &Term) -> String {
    let mut parts = Vec::new();
    if b.canonical != a.canonical {
        parts.push(format!("renamed from {:?}", b.canonical));
    }
    let added: Vec<&String> = a.sounds_like.iter().filter(|x| !b.sounds_like.contains(x)).collect();
    if !added.is_empty() {
        parts.push(format!("+like {added:?}"));
    }
    if b.context != a.context {
        parts.push(format!("context {:?}", a.context));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(", "))
    }
}

/// Tell a running daemon to reload the dictionary (ignore if it is not running).
fn notify_daemon(cfg: &Config) {
    let _ = daemon::send(cfg, &Request::Reload);
}

fn history_cmd(cfg: Config, cmd: HistoryCmd) -> Result<()> {
    let engine = Engine::new(cfg, cli_notifier())?;
    let line = |d: &cheapspr::db::Dictation, score: Option<f32>| {
        let s = score.map(|s| format!("{s:.2} ")).unwrap_or_default();
        let when = d.created_at.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M");
        println!("#{:<5} {s}{when} [{}{}] {}", d.id, d.kind, if d.app_id.is_empty() { String::new() } else { format!(" {}", d.app_id) }, d.final_text);
    };
    match cmd {
        HistoryCmd::List { limit } => {
            for d in engine.with_db(|db| db.recent(limit))?.iter().rev() {
                line(d, None);
            }
        }
        HistoryCmd::Search { query, sounds_like, limit } => {
            if sounds_like {
                for (s, d) in engine.history_sounds_like(&query, limit)? {
                    line(&d, Some(s));
                }
            } else {
                for d in engine.with_db(|db| db.search_text(&query, limit))? {
                    line(&d, None);
                }
            }
        }
        HistoryCmd::Show { id } => {
            let d = engine.with_db(|db| db.dictation(id))?.ok_or_else(|| anyhow!("no dictation #{id}"))?;
            println!("{}", serde_json::to_string_pretty(&d)?);
        }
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
