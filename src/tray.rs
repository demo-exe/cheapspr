//! StatusNotifierItem tray icon (works with waybar, KDE, GNOME + AppIndicator extension, ...).

use anyhow::Result;
use ksni::TrayMethods;
use tokio::sync::{mpsc, watch};

use crate::config::{data_dir, default_config_path, Config};
use crate::daemon::{Mode, Request, Status};

struct CheapsprTray {
    status: Status,
    cmd: mpsc::UnboundedSender<Request>,
    dictionary_path: std::path::PathBuf,
}

fn open(path: &std::path::Path) {
    let _ = std::process::Command::new("xdg-open")
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

impl ksni::Tray for CheapsprTray {
    fn id(&self) -> String {
        "cheapspr".into()
    }

    fn title(&self) -> String {
        "cheapspr".into()
    }

    fn icon_name(&self) -> String {
        match &self.status {
            Status::Idle => "audio-input-microphone",
            Status::Recording { .. } => "media-record",
            Status::Processing { .. } => "emblem-synchronizing",
            Status::Confirm => "mail-send",
            Status::Error { .. } => "dialog-error",
        }
        .into()
    }

    fn status(&self) -> ksni::Status {
        match self.status {
            Status::Recording { .. } => ksni::Status::NeedsAttention,
            _ => ksni::Status::Active,
        }
    }

    fn attention_icon_name(&self) -> String {
        "media-record".into()
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        let description = match &self.status {
            Status::Idle => "Idle".to_string(),
            Status::Recording { mode } => format!("Recording ({mode})…"),
            Status::Processing { mode } => format!("Processing ({mode})…"),
            Status::Confirm => "Press the dictate key again for Enter".to_string(),
            Status::Error { message } => format!("Error: {message}"),
        };
        ksni::ToolTip { title: "cheapspr".into(), description, icon_name: self.icon_name(), icon_pixmap: vec![] }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        let _ = self.cmd.send(Request::Toggle { mode: Mode::Dictate });
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::*;
        let recording = matches!(self.status, Status::Recording { .. });
        let state_label = match &self.status {
            Status::Idle => "Idle".to_string(),
            Status::Recording { mode } => format!("● Recording ({mode})"),
            Status::Processing { mode } => format!("Processing ({mode})…"),
            Status::Confirm => "Dictate key presses Enter".to_string(),
            Status::Error { message } => format!("Error: {}", message.chars().take(60).collect::<String>()),
        };
        vec![
            StandardItem { label: state_label, enabled: false, ..Default::default() }.into(),
            MenuItem::Separator,
            StandardItem {
                label: if recording { "Stop recording".into() } else { "Dictate".into() },
                icon_name: "audio-input-microphone".into(),
                activate: Box::new(|t: &mut Self| {
                    let _ = t.cmd.send(Request::Toggle { mode: Mode::Dictate });
                }),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Fixup last dictation".into(),
                icon_name: "edit-undo".into(),
                enabled: !recording,
                activate: Box::new(|t: &mut Self| {
                    let _ = t.cmd.send(Request::Toggle { mode: Mode::Fixup });
                }),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Cancel recording".into(),
                enabled: recording,
                activate: Box::new(|t: &mut Self| {
                    let _ = t.cmd.send(Request::Cancel);
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: "Edit dictionary".into(),
                icon_name: "accessories-dictionary".into(),
                activate: Box::new(|t: &mut Self| open(&t.dictionary_path)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Open config".into(),
                activate: Box::new(|_| {
                    let p = default_config_path();
                    if !p.exists() {
                        if let Some(d) = p.parent() {
                            let _ = std::fs::create_dir_all(d);
                        }
                        let _ = std::fs::write(&p, crate::config::DEFAULT_CONFIG_TOML);
                    }
                    open(&p)
                }),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Open data folder".into(),
                activate: Box::new(|_| open(&data_dir())),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Reload dictionary".into(),
                activate: Box::new(|t: &mut Self| {
                    let _ = t.cmd.send(Request::Reload);
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: "Quit".into(),
                icon_name: "application-exit".into(),
                activate: Box::new(|t: &mut Self| {
                    let _ = t.cmd.send(Request::Quit);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

pub async fn spawn(cfg: Config, mut status: watch::Receiver<Status>, cmd: mpsc::UnboundedSender<Request>) -> Result<()> {
    let tray = CheapsprTray { status: status.borrow().clone(), cmd, dictionary_path: cfg.dictionary_toml_path() };
    let handle = tray.spawn().await.map_err(|e| anyhow::anyhow!("{e}"))?;
    tokio::spawn(async move {
        while status.changed().await.is_ok() {
            let s = status.borrow().clone();
            if handle.update(|t: &mut CheapsprTray| t.status = s).await.is_none() {
                break;
            }
        }
    });
    Ok(())
}
