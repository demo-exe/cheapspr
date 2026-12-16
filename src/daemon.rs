//! Background daemon: hotkey RPC socket (driven by niri key bindings), recording state machine,
//! text delivery, tray status, dictionary-file watcher and the optional HTTP API.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot, watch, Mutex};

use crate::commands::Command;
use crate::config::Config;
use crate::desktop::{self, Delivery};
use crate::engine::{Depth, Engine, WindowCtx};
use crate::recorder::Recording;
use crate::sound::{self, Cue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Dictate,
    Fixup,
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Mode::Dictate => "dictate",
            Mode::Fixup => "fixup",
        })
    }
}

/// What the tray shows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum Status {
    Idle,
    Recording { mode: Mode },
    Processing { mode: Mode },
    /// Text was just inserted; the dictate hotkey presses Enter.
    Confirm,
    Error { message: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "lowercase")]
pub enum Request {
    Toggle { mode: Mode },
    Start { mode: Mode },
    Stop,
    Cancel,
    Status,
    Reload,
    Quit,
    /// A dictionary or history command, for the database at `db`.
    Run { db: PathBuf, command: Command },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub ok: bool,
    pub message: String,
    #[serde(default)]
    pub state: serde_json::Value,
    /// The daemon serves another database and did not run the command.
    #[serde(default)]
    pub other_db: bool,
}

// Only one State exists, so the size of the Recording variant does not matter.
#[allow(clippy::large_enum_variant)]
enum State {
    Idle,
    Recording { id: u64, mode: Mode, rec: Recording, ctx: WindowCtx, cues: Option<sound::Session> },
    Processing { mode: Mode },
}

#[derive(Debug, Clone)]
struct LastOutput {
    dictation_id: i64,
    window_id: Option<i64>,
    inserted: String,
}

/// Text that the dictate hotkey can confirm with Enter.
struct Confirm {
    window_id: i64,
    until: Instant,
    cues: Option<sound::Session>,
}

pub struct Daemon {
    engine: Arc<Engine>,
    state: Mutex<State>,
    next_recording_id: std::sync::atomic::AtomicU64,
    last: Mutex<Option<LastOutput>>,
    confirm: std::sync::Mutex<Option<Confirm>>,
    /// The latest inserted text was followed by our Enter, so it cannot be replaced in place.
    entered: std::sync::atomic::AtomicBool,
    status: watch::Sender<Status>,
    quit: mpsc::UnboundedSender<()>,
    warned_no_llm: std::sync::atomic::AtomicBool,
}

impl Daemon {
    fn cfg(&self) -> &Config {
        &self.engine.cfg
    }

    fn set_status(&self, s: Status) {
        let _ = self.status.send(s);
    }

    fn notify(&self, title: &str, body: &str) {
        if self.cfg().daemon.notifications {
            desktop::notify(title, body);
        }
    }

    fn state_json(&self) -> serde_json::Value {
        serde_json::to_value(&*self.status.borrow()).unwrap_or_default()
    }

    pub async fn handle(self: &Arc<Self>, req: Request) -> Response {
        let r = match req {
            Request::Toggle { mode } => self.toggle(mode).await,
            Request::Start { mode } => self.start(mode).await,
            Request::Stop => self.stop().await,
            Request::Cancel => self.cancel().await,
            Request::Status => Ok("ok".into()),
            Request::Reload => self.engine.reload_dictionary().map(|_| "dictionary reloaded".into()),
            Request::Run { db, command } => {
                if db != self.cfg().db_path() {
                    return Response { ok: false, message: "other database".into(), state: self.state_json(), other_db: true };
                }
                let engine = self.engine.clone();
                tokio::task::spawn_blocking(move || command.run(&engine)).await.unwrap_or_else(|e| Err(e.into()))
            }
            Request::Quit => {
                let _ = self.quit.send(());
                Ok("bye".into())
            }
        };
        match r {
            Ok(message) => Response { ok: true, message, state: self.state_json(), other_db: false },
            Err(e) => Response { ok: false, message: format!("{e:#}"), state: self.state_json(), other_db: false },
        }
    }

    fn take_confirm(&self) -> Option<Confirm> {
        self.confirm.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Let the dictate hotkey press Enter for a while, after `text` was inserted into `window_id`.
    fn offer_enter(self: &Arc<Self>, window_id: Option<i64>, text: &str) {
        self.entered.store(false, Ordering::SeqCst);
        // Without a window id there is no telling whether the text is still in focus.
        let (true, Some(window_id)) = (self.cfg().confirm.enabled, window_id) else { return };
        let until = Instant::now() + self.cfg().confirm.window(text);
        let cues = sound::Session::start_silent(self.cfg());
        *self.confirm.lock().unwrap_or_else(|e| e.into_inner()) = Some(Confirm { window_id, until, cues });
        self.set_status(Status::Confirm);
        let me = Arc::clone(self);
        tokio::spawn(async move {
            tokio::time::sleep_until(until.into()).await;
            {
                let mut c = me.confirm.lock().unwrap_or_else(|e| e.into_inner());
                if c.as_ref().is_none_or(|c| c.until != until) {
                    return;
                }
                if let Some(s) = c.take().and_then(|c| c.cues) {
                    s.finish(me.cfg(), Cue::Expire);
                }
            }
            me.end_confirm_status().await;
        });
    }

    async fn end_confirm_status(&self) {
        let status = match &*self.state.lock().await {
            State::Processing { mode } => Status::Processing { mode: *mode },
            _ => Status::Idle,
        };
        self.status.send_if_modified(|s| {
            let showing = *s == Status::Confirm;
            if showing {
                *s = status;
            }
            showing
        });
    }

    /// Press Enter if text was just inserted and its window still has the focus.
    async fn confirm_with_enter(&self) -> Result<bool> {
        let pressed = Instant::now();
        let Some(c) = self.take_confirm() else { return Ok(false) };
        self.end_confirm_status().await;
        if pressed > c.until || desktop::focused_window(self.cfg()).await.window_id != Some(c.window_id) {
            return Ok(false);
        }
        self.entered.store(true, Ordering::SeqCst);
        if let Some(l) = self.last.lock().await.as_mut() {
            l.window_id = None;
        }
        desktop::press_enter(self.cfg(), pressed).await.context("pressing Enter")?;
        if let Some(s) = c.cues {
            s.finish(self.cfg(), Cue::Enter);
        }
        tracing::info!("confirmed with Enter");
        Ok(true)
    }

    async fn set_last(&self, dictation_id: i64, window_id: Option<i64>, inserted: String) {
        let mut last = self.last.lock().await;
        let window_id = window_id.filter(|_| !self.entered.load(Ordering::SeqCst));
        *last = Some(LastOutput { dictation_id, window_id, inserted });
    }

    async fn toggle(self: &Arc<Self>, mode: Mode) -> Result<String> {
        if mode == Mode::Dictate && self.confirm_with_enter().await? {
            return Ok("enter".into());
        }
        let recording = matches!(*self.state.lock().await, State::Recording { .. });
        if recording {
            self.stop().await
        } else {
            self.start(mode).await
        }
    }

    async fn start(self: &Arc<Self>, mode: Mode) -> Result<String> {
        let mut st = self.state.lock().await;
        match &*st {
            State::Recording { mode: m, .. } => return Ok(format!("already recording ({m})")),
            State::Processing { mode: m } => bail!("busy processing the previous {m}"),
            State::Idle => {}
        }
        if mode == Mode::Fixup {
            if let Some(why) = self.engine.fixup_unavailable() {
                bail!("fixup is not available: {why}");
            }
        }
        let ctx = desktop::focused_window(self.cfg()).await;
        let rec = Recording::start(&self.cfg().recorder).await?;
        let id = self.next_recording_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cues = sound::Session::start(self.cfg());
        *st = State::Recording { id, mode, rec, ctx, cues };
        drop(st);
        self.take_confirm();
        if mode == Mode::Dictate {
            self.engine.prepare_correction();
        }
        // The speech model may have been unloaded while idle.
        let engine = Arc::clone(&self.engine);
        tokio::spawn(async move {
            if let Err(e) = engine.preload().await {
                tracing::warn!("loading the speech model: {e:#}");
            }
        });
        self.set_status(Status::Recording { mode });
        if self.cfg().daemon.notify_recording {
            self.notify(if mode == Mode::Fixup { "Recording fixup…" } else { "Recording…" }, "Press the key again to stop");
        }
        // Safety net: stop at max_seconds.
        let me = Arc::clone(self);
        let max = self.cfg().recorder.max_seconds.max(5);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(max)).await;
            let _ = me.stop_recording(Some(id)).await;
        });
        Ok(format!("recording ({mode})"))
    }

    async fn stop(self: &Arc<Self>) -> Result<String> {
        self.stop_recording(None).await
    }

    /// Stop the active recording; with `only`, do nothing unless it is the one with that id.
    async fn stop_recording(self: &Arc<Self>, only: Option<u64>) -> Result<String> {
        let mut st = self.state.lock().await;
        let prev = std::mem::replace(&mut *st, State::Idle);
        let (mode, rec, ctx, cues) = match prev {
            State::Recording { id, mode, rec, ctx, cues } if only.is_none_or(|o| o == id) => (mode, rec, ctx, cues),
            other => {
                *st = other;
                return Ok("not recording".into());
            }
        };
        *st = State::Processing { mode };
        drop(st);
        if let Some(c) = cues {
            c.finish(self.cfg(), Cue::Stop);
        }
        self.set_status(Status::Processing { mode });
        let stopped = Instant::now();
        let me = Arc::clone(self);
        tokio::spawn(async move {
            let r = match mode {
                Mode::Dictate => me.process_dictation(rec, ctx, stopped).await,
                Mode::Fixup => me.process_fixup(rec, ctx, stopped).await,
            };
            me.engine.release_correction();
            *me.state.lock().await = State::Idle;
            match r {
                Ok(()) => {
                    me.status.send_if_modified(|s| {
                        let done = matches!(s, Status::Processing { .. });
                        if done {
                            *s = Status::Idle;
                        }
                        done
                    });
                }
                Err(e) => {
                    tracing::error!("{mode} failed: {e:#}");
                    me.notify(&format!("cheapspr: {mode} failed"), &format!("{e:#}"));
                    me.set_status(Status::Error { message: format!("{e:#}") });
                    let me2 = Arc::clone(&me);
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        if matches!(*me2.status.borrow(), Status::Error { .. }) {
                            me2.set_status(Status::Idle);
                        }
                    });
                }
            }
        });
        Ok(format!("processing ({mode})"))
    }

    async fn cancel(self: &Arc<Self>) -> Result<String> {
        if self.take_confirm().is_some() {
            self.end_confirm_status().await;
            return Ok("the dictate key starts a recording again".into());
        }
        let mut st = self.state.lock().await;
        let prev = std::mem::replace(&mut *st, State::Idle);
        match prev {
            State::Recording { rec, cues, .. } => {
                drop(st);
                rec.cancel().await;
                self.engine.release_correction();
                if let Some(c) = cues {
                    c.finish(self.cfg(), Cue::Cancel);
                }
                self.set_status(Status::Idle);
                Ok("cancelled".into())
            }
            other => {
                *st = other;
                Ok("nothing to cancel".into())
            }
        }
    }

    /// Insert a dictation into the focused window. Returns the window, the inserted text and the outcome.
    async fn deliver_dictation(self: &Arc<Self>, ctx: &WindowCtx, text: &str, stopped: Instant) -> (WindowCtx, String, Result<Delivery>) {
        let mut text = text.to_string();
        if self.cfg().output.append_space && !text.ends_with(['\n', ' ']) {
            text.push(' ');
        }
        let now = desktop::focused_window(self.cfg()).await;
        let target = if now.window_id.is_some() || !now.app_id.is_empty() { now } else { ctx.clone() };
        let outcome = desktop::deliver(self.cfg(), &target, &text, 0, stopped).await;
        if matches!(outcome, Ok(Delivery::Inserted)) {
            self.offer_enter(target.window_id, &text);
        }
        (target, text, outcome)
    }

    async fn process_dictation(self: &Arc<Self>, rec: Recording, ctx: WindowCtx, stopped: Instant) -> Result<()> {
        let audio = rec.stop().await?;
        if audio.duration_secs() < 0.3 || audio.rms() < 0.0005 {
            self.notify("cheapspr", "Nothing recorded (check the microphone)");
            return Ok(());
        }
        // Insert the text while the model is still listing its corrections.
        let (tx, early) = oneshot::channel();
        let (res, delivered) = tokio::join!(
            self.engine.dictate_audio_early(&audio, &ctx, "dictate", Depth::Full, Some(tx)),
            async {
                match early.await {
                    Ok(text) if !text.trim().is_empty() => Some(self.deliver_dictation(&ctx, &text, stopped).await),
                    _ => None,
                }
            }
        );
        let res = res?;
        if let Some(e) = &res.llm_error {
            let unavailable = self.engine.correct_unavailable().is_some();
            if !unavailable || !self.warned_no_llm.swap(true, std::sync::atomic::Ordering::Relaxed) {
                self.notify("cheapspr: correction skipped", e);
            }
        }
        if res.final_text.trim().is_empty() {
            self.notify("cheapspr", "No speech recognized");
            return Ok(());
        }
        let (target, text, delivered) = match delivered {
            Some(d) => d,
            None => self.deliver_dictation(&ctx, &res.final_text, stopped).await,
        };
        crate::trace::write_json_at(
            res.debug_dir.as_deref(),
            "delivery.json",
            &serde_json::json!({"target": target, "text": text, "outcome": match &delivered {
                Ok(Delivery::Inserted) => "inserted".to_string(),
                Ok(Delivery::ClipboardOnly) => "clipboard".to_string(),
                Err(e) => format!("error: {e:#}"),
            }}),
        );
        match delivered {
            Ok(Delivery::Inserted) => {}
            Ok(Delivery::ClipboardOnly) => self.notify("Copied to clipboard", &res.final_text),
            Err(e) => {
                desktop::clipboard_set(&text).await.ok();
                return Err(e.context("inserting text (the text is on the clipboard)"));
            }
        }
        self.engine.record_inserted(res.id, &text);
        self.set_last(res.id, target.window_id, text).await;
        Ok(())
    }

    async fn process_fixup(self: &Arc<Self>, rec: Recording, ctx: WindowCtx, stopped: Instant) -> Result<()> {
        let audio = rec.stop().await?;
        if audio.duration_secs() < 0.3 || audio.rms() < 0.0005 {
            self.notify("cheapspr", "Nothing recorded for the fixup");
            return Ok(());
        }
        let last = self.last.lock().await.clone();
        let target = last.as_ref().map(|l| l.dictation_id);
        let res = self.engine.fixup_audio(&audio, &ctx, target).await?;
        let mut text = res.text.clone();
        if self.cfg().output.append_space && !text.is_empty() && !text.ends_with(['\n', ' ']) {
            text.push(' ');
        }
        let now = desktop::focused_window(self.cfg()).await;
        let same_window = match &last {
            Some(l) => l.window_id.is_some() && l.window_id == now.window_id,
            None => false,
        };
        let explanation = if res.outcome.explanation.is_empty() { res.text.clone() } else { res.outcome.explanation.clone() };
        crate::trace::write_json_at(
            res.debug_dir.as_deref(),
            "delivery.json",
            &serde_json::json!({"target": now, "text": text, "replace_previous": same_window, "previous": last.as_ref().map(|l| &l.inserted)}),
        );
        if same_window && self.cfg().output.method != "clipboard" {
            let back = last.as_ref().map(|l| char_len(&l.inserted)).unwrap_or(0);
            desktop::deliver(self.cfg(), &now, &text, back, stopped).await?;
            self.offer_enter(now.window_id, &text);
            self.notify("Fixed", &explanation);
        } else {
            desktop::clipboard_set(&text).await?;
            self.notify("Fixed text copied to clipboard", &format!("The focus changed or the text was already sent, so nothing was replaced. {explanation}"));
        }
        self.engine.record_inserted(res.id, &text);
        self.set_last(res.id, now.window_id, text).await;
        Ok(())
    }
}

/// Number of cursor steps the text occupies (CRLF counts once).
fn char_len(s: &str) -> usize {
    s.replace("\r\n", "\n").chars().count()
}

// ------------------------------------------------------------------- socket

const BAD_REQUEST: &str = "bad request";

async fn serve_conn(daemon: Arc<Daemon>, stream: UnixStream) -> Result<()> {
    let (r, mut w) = stream.into_split();
    let mut lines = BufReader::new(r).lines();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Request>(&line) {
            Ok(req) => daemon.handle(req).await,
            Err(e) => Response { ok: false, message: format!("{BAD_REQUEST}: {e}"), state: serde_json::Value::Null, other_db: false },
        };
        let mut out = serde_json::to_string(&resp)?;
        out.push('\n');
        w.write_all(out.as_bytes()).await?;
    }
    Ok(())
}

/// Send one request to the running daemon and wait for its answer. Blocking std I/O on purpose:
/// hotkeys run this for every press, so it must not pay for an async runtime.
pub fn send(cfg: &Config, req: &Request) -> Result<Response> {
    let path = cfg.socket_path();
    let stream = std::os::unix::net::UnixStream::connect(&path)
        .with_context(|| format!("connecting to {} — is `cheapspr daemon` running?", path.display()))?;
    ask(stream, req, Duration::from_secs(10))
}

/// Run a command in the daemon and return its output. None when no daemon serves our database.
pub fn run_command(cfg: &Config, command: &Command) -> Result<Option<String>> {
    use std::io::ErrorKind::{ConnectionRefused, NotFound};
    let path = cfg.socket_path();
    let stream = match std::os::unix::net::UnixStream::connect(&path) {
        Err(e) if matches!(e.kind(), ConnectionRefused | NotFound) => return Ok(None),
        r => r.with_context(|| format!("connecting to {}", path.display()))?,
    };
    let r = ask(stream, &Request::Run { db: cfg.db_path(), command: command.clone() }, Duration::from_secs(60))?;
    match r {
        Response { ok: true, message, .. } => Ok(Some(message)),
        Response { other_db: true, .. } => Ok(None),
        Response { message, .. } if message.starts_with(BAD_REQUEST) => {
            bail!("the running daemon is a different version of cheapspr; restart it (systemctl --user restart cheapspr)")
        }
        Response { message, .. } => bail!("{message}"),
    }
}

fn ask(mut stream: std::os::unix::net::UnixStream, req: &Request, timeout: Duration) -> Result<Response> {
    use std::io::{BufRead, Write};
    stream.set_read_timeout(Some(timeout))?;
    let mut line = serde_json::to_string(req)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    let mut resp = String::new();
    match std::io::BufReader::new(stream).read_line(&mut resp) {
        Ok(0) => bail!("daemon closed the connection"),
        Ok(_) => Ok(serde_json::from_str(&resp)?),
        Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
            bail!("daemon did not answer")
        }
        Err(e) => Err(e.into()),
    }
}

async fn bind_socket(path: &Path) -> Result<UnixListener> {
    if path.exists() {
        if UnixStream::connect(path).await.is_ok() {
            bail!("another cheapspr daemon is already running ({})", path.display());
        }
        std::fs::remove_file(path).ok();
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let l = UnixListener::bind(path).with_context(|| format!("binding {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).ok();
    }
    Ok(l)
}

pub async fn run(cfg: Config) -> Result<()> {
    let notifications = cfg.daemon.notifications;
    let notifier: crate::engine::Notifier = Arc::new(move |t: &str, b: &str| {
        tracing::info!("{t}: {b}");
        if notifications {
            desktop::notify(t, b);
        }
    });
    let engine = Engine::new(cfg.clone(), notifier)?;
    let socket = cfg.socket_path();
    let listener = bind_socket(&socket).await?;

    // Dictionary TOML view: apply edits made while we were not running, then watch.
    if cfg.dictionary_toml_path().exists() {
        match engine.sync_toml_if_changed() {
            Ok(Some(rep)) => tracing::info!("dictionary file synced: {rep}"),
            Ok(None) => {}
            Err(e) => tracing::warn!("dictionary file not applied: {e:#}"),
        }
    } else {
        engine.write_toml_view();
    }

    let (status_tx, status_rx) = watch::channel(Status::Idle);
    let (quit_tx, mut quit_rx) = mpsc::unbounded_channel();
    let daemon = Arc::new(Daemon {
        engine: engine.clone(),
        state: Mutex::new(State::Idle),
        next_recording_id: Default::default(),
        last: Mutex::new(None),
        confirm: Default::default(),
        entered: Default::default(),
        status: status_tx,
        quit: quit_tx,
        warned_no_llm: Default::default(),
    });

    if let Some(why) = engine.correct_unavailable().filter(|_| engine.cfg.llm.correct.enabled) {
        tracing::warn!("dictation works but without LLM correction: {why}");
    }
    if let Some(why) = engine.fixup_unavailable() {
        tracing::warn!("fixup is disabled: {why}");
    }

    // Preload the ASR model in the background.
    {
        let e = engine.clone();
        let d = daemon.clone();
        tokio::spawn(async move {
            if let Err(err) = e.preload().await {
                tracing::error!("loading ASR model: {err:#}");
                d.notify("cheapspr: ASR model failed to load", &format!("{err:#}"));
            }
        });
    }

    // Dictionary file watcher.
    {
        let e = engine.clone();
        let d = daemon.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                match e.sync_toml_if_changed() {
                    Ok(Some(rep)) => d.notify("Dictionary updated", &rep.to_string()),
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!("dictionary file: {err:#}");
                        tokio::time::sleep(Duration::from_secs(10)).await;
                    }
                }
            }
        });
    }

    // HTTP API.
    if cfg.server.enabled {
        let e = engine.clone();
        tokio::spawn(async move {
            if let Err(err) = crate::server::serve(e).await {
                tracing::error!("HTTP API: {err:#}");
            }
        });
    }

    // Tray.
    #[cfg(feature = "tray")]
    if cfg.daemon.tray {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<Request>();
        match crate::tray::spawn(cfg.clone(), status_rx.clone(), cmd_tx).await {
            Ok(()) => {
                let d = daemon.clone();
                tokio::spawn(async move {
                    while let Some(req) = cmd_rx.recv().await {
                        let resp = d.handle(req).await;
                        if !resp.ok {
                            d.notify("cheapspr", &resp.message);
                        }
                    }
                });
            }
            Err(e) => tracing::warn!("tray unavailable: {e:#}"),
        }
    }
    let _ = &status_rx;

    tracing::info!("daemon ready; socket {}", socket.display());
    loop {
        tokio::select! {
            acc = listener.accept() => {
                match acc {
                    Ok((stream, _)) => {
                        let d = daemon.clone();
                        tokio::spawn(async move {
                            if let Err(e) = serve_conn(d, stream).await {
                                tracing::debug!("rpc connection: {e:#}");
                            }
                        });
                    }
                    Err(e) => tracing::warn!("accept: {e}"),
                }
            }
            _ = quit_rx.recv() => break,
            _ = tokio::signal::ctrl_c() => break,
            _ = sigterm() => break,
        }
    }
    std::fs::remove_file(&socket).ok();
    tracing::info!("daemon stopped");
    Ok(())
}

async fn sigterm() {
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(mut s) => {
            s.recv().await;
        }
        Err(_) => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_wire_format() {
        let r: Request = serde_json::from_str(r#"{"cmd":"toggle","mode":"fixup"}"#).unwrap();
        assert!(matches!(r, Request::Toggle { mode: Mode::Fixup }));
        assert_eq!(serde_json::to_string(&Request::Cancel).unwrap(), r#"{"cmd":"cancel"}"#);
        assert_eq!(char_len("ab\r\nc"), 4);
    }

    #[tokio::test]
    async fn safety_timer_only_stops_its_own_recording() {
        let mut cfg = Config::default();
        cfg.sounds.enabled = false;
        cfg.llm.correct.enabled = false;
        cfg.asr.backend = "openai".into(); // nothing to preload
        cfg.daemon.notifications = false;
        cfg.daemon.window_provider = "none".into();
        cfg.recorder.command = vec!["sleep".into(), "60".into()];
        let (status, _status_rx) = watch::channel(Status::Idle);
        let (quit, _quit_rx) = mpsc::unbounded_channel();
        let d = Arc::new(Daemon {
            engine: Engine::from_db(cfg, crate::db::Db::open_in_memory().unwrap(), Arc::new(|_, _| {})).unwrap(),
            state: Mutex::new(State::Idle),
            next_recording_id: Default::default(),
            last: Mutex::new(None),
            confirm: Default::default(),
            entered: Default::default(),
            status,
            quit,
            warned_no_llm: Default::default(),
        });

        d.start(Mode::Dictate).await.unwrap();
        d.cancel().await.unwrap();
        d.start(Mode::Dictate).await.unwrap();

        d.stop_recording(Some(0)).await.unwrap();
        assert!(matches!(*d.state.lock().await, State::Recording { id: 1, .. }));
        d.stop_recording(Some(1)).await.unwrap();
        assert!(!matches!(*d.state.lock().await, State::Recording { .. }));
    }
}
