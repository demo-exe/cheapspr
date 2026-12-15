//! OpenAI-compatible transcription API (what Orca's "custom OpenAI-compatible endpoint" calls).
//!
//! `POST /v1/audio/transcriptions` (multipart: file, model, language|languages[], prompt, response_format)
//! `GET  /v1/models`, `GET /health`.

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use crate::audio;
use crate::engine::{Depth, Engine, WindowCtx};

#[derive(Clone)]
struct AppState {
    engine: Arc<Engine>,
}

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    let msg = msg.into();
    (status, Json(json!({"error": {"message": msg, "type": "invalid_request_error"}}))).into_response()
}

fn authorized(engine: &Engine, headers: &HeaderMap) -> bool {
    let want = engine.cfg.server.api_key.trim();
    if want.is_empty() {
        return true;
    }
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|k| k.trim() == want)
        .unwrap_or(false)
}

async fn transcriptions(State(st): State<AppState>, headers: HeaderMap, mut mp: Multipart) -> Response {
    if !authorized(&st.engine, &headers) {
        return error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let mut file: Option<(Vec<u8>, Option<String>)> = None;
    let mut model = String::from("full");
    let mut format = String::from("json");
    loop {
        let field = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad multipart body: {e}")),
        };
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                let ext = field
                    .file_name()
                    .and_then(|n| n.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()));
                match field.bytes().await {
                    Ok(b) => file = Some((b.to_vec(), ext)),
                    Err(e) => return error(StatusCode::BAD_REQUEST, format!("reading file: {e}")),
                }
            }
            "model" => model = field.text().await.unwrap_or_default(),
            "response_format" => format = field.text().await.unwrap_or_default(),
            // language / languages[] / prompt / temperature are accepted and ignored:
            // Parakeet detects the language itself and the dictionary replaces prompting.
            _ => {
                let _ = field.bytes().await;
            }
        }
    }
    let Some((bytes, ext)) = file else {
        return error(StatusCode::BAD_REQUEST, "missing 'file' field");
    };
    let audio = match tokio::task::spawn_blocking(move || audio::decode_bytes(&bytes, ext.as_deref())).await {
        Ok(Ok(a)) => a,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let duration = audio.duration_secs();
    let ctx = WindowCtx { bucket_override: Some("api".into()), app_id: "api".into(), ..Default::default() };
    let depth = Depth::parse(&model);
    let res = match st.engine.dictate_audio(&audio, &ctx, "api", depth).await {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("transcription failed: {e:#}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"));
        }
    };
    if let Some(e) = &res.llm_error {
        tracing::warn!("LLM stage: {e}");
    }
    let text = res.final_text;
    match format.as_str() {
        "text" => text.into_response(),
        "srt" => format!("1\n00:00:00,000 --> {}\n{}\n", srt_time(duration, ','), text).into_response(),
        "vtt" => format!("WEBVTT\n\n00:00:00.000 --> {}\n{}\n", srt_time(duration, '.'), text).into_response(),
        "verbose_json" => Json(json!({
            "task": "transcribe",
            "language": "",
            "duration": duration,
            "text": text,
            "segments": [{"id": 0, "start": 0.0, "end": duration, "text": text}],
        }))
        .into_response(),
        _ => Json(json!({"text": text})).into_response(),
    }
}

fn srt_time(secs: f32, sep: char) -> String {
    let ms = (secs * 1000.0) as u64;
    format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
}

async fn models() -> Json<serde_json::Value> {
    let m = |id: &str| json!({"id": id, "object": "model", "owned_by": "cheapspr"});
    Json(json!({"object": "list", "data": [m("full"), m("dict"), m("raw")]}))
}

async fn health(State(st): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "ok": true,
        "llm": st.engine.correct_unavailable().is_none(),
        "dictionary_terms": st.engine.with_dict(|d| d.len()),
    }))
}

pub fn router(engine: Arc<Engine>) -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/audio/transcriptions", post(transcriptions))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(AppState { engine })
}

pub async fn serve(engine: Arc<Engine>) -> anyhow::Result<()> {
    let addr = engine.cfg.server.listen.clone();
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| anyhow::anyhow!("binding {addr}: {e}"))?;
    tracing::info!("OpenAI-compatible API on http://{addr}/v1 (POST /v1/audio/transcriptions)");
    axum::serve(listener, router(engine)).await?;
    Ok(())
}
