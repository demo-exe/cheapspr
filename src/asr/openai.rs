//! Remote ASR via any OpenAI-compatible `/v1/audio/transcriptions` endpoint.

use std::time::Duration;

use anyhow::{anyhow, bail, Result};

use crate::audio::{encode_wav, Audio};
use crate::config::Config;

pub fn endpoint_url(base: &str) -> String {
    let b = base.trim_end_matches('/');
    if b.ends_with("/audio/transcriptions") {
        b.to_string()
    } else {
        format!("{b}/audio/transcriptions")
    }
}

pub async fn transcribe(http: &reqwest::Client, cfg: &Config, audio: &Audio, terms: &[String]) -> Result<String> {
    let o = &cfg.asr.openai;
    let url = endpoint_url(&o.base_url);
    let wav = encode_wav(audio);
    let part = reqwest::multipart::Part::bytes(wav).file_name("dictation.wav").mime_str("audio/wav")?;
    let mut form = reqwest::multipart::Form::new()
        .text("model", o.model.clone())
        .text("response_format", "json")
        .part("file", part);
    let lang = cfg.asr.language.as_str();
    if lang != "auto" && !lang.is_empty() {
        form = form.text("language", lang.to_string());
    }
    if !o.prompt.is_empty() {
        let joined = terms.iter().take(80).cloned().collect::<Vec<_>>().join(", ");
        let prompt = o.prompt.replace("{terms}", &joined);
        if !prompt.trim().is_empty() {
            form = form.text("prompt", prompt);
        }
    }
    let mut req = http.post(&url).multipart(form).timeout(Duration::from_secs(o.timeout_secs.max(5)));
    if let Some(key) = cfg.openai_asr_key() {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.map_err(|e| anyhow!("POST {url}: {e}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let msg = body["error"]["message"].as_str().map(str::to_string).unwrap_or_else(|| body.to_string());
        bail!("{status}: {msg}");
    }
    body["text"]
        .as_str()
        .map(|s| s.trim().to_string())
        .ok_or_else(|| anyhow!("response had no text field"))
}
