//! Minimal client for OpenRouter's Anthropic-compatible Messages API (`{base_url}/v1/messages`).

use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

pub const API_VERSION: &str = "2026-10-21";

#[derive(Clone)]
pub struct OpenRouter {
    http: reqwest::Client,
    base_url: String,
    key: Option<String>,
    providers: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("no OpenRouter API key configured (set OPENROUTER_API_KEY or llm.api_key_file)")]
    NoKey,
    #[error("OpenRouter API {status}: {message}")]
    Status { status: u16, message: String },
    #[error("request timed out")]
    Timeout,
    #[error("network error: {0}")]
    Network(String),
}

impl OpenRouter {
    pub fn new(http: reqwest::Client, base_url: &str, key: Option<String>, providers: Vec<String>) -> OpenRouter {
        OpenRouter { http, base_url: base_url.trim_end_matches('/').to_string(), key, providers }
    }

    pub fn has_key(&self) -> bool {
        self.key.is_some()
    }

    /// POST /v1/messages.
    /// Retries 429/5xx/529 and network errors up to 2 times.
    pub async fn messages(&self, body: &Value, timeout: Duration) -> Result<Value, ApiError> {
        let key = self.key.as_deref().ok_or(ApiError::NoKey)?;
        let url = format!("{}/v1/messages", self.base_url);
        let mut body = body.clone();
        if !self.providers.is_empty() {
            body["provider"] = json!({"order": self.providers, "allow_fallbacks": true});
        }
        let trace = crate::trace::Trace::current();
        let mut attempt = 0;
        loop {
            attempt += 1;
            let sent = std::time::Instant::now();
            let record = |status: Option<u16>, response: Value| {
                if let Some(t) = &trace {
                    t.numbered(
                        "llm",
                        &json!({
                            "url": url, "attempt": attempt, "status": status,
                            "elapsed_ms": sent.elapsed().as_millis() as u64,
                            "request": body, "response": response,
                        }),
                    );
                }
            };
            let mut req = self
                .http
                .post(&url)
                .timeout(timeout)
                .header("anthropic-version", API_VERSION)
                .header("content-type", "application/json")
                .json(&body);
            req = req.bearer_auth(key).header("X-Title", "cheapspr");
            let result = req.send().await;
            let retryable;
            let err = match result {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok());
                    let text = resp.text().await.map_err(|e| ApiError::Network(e.to_string()))?;
                    record(Some(status), serde_json::from_str(&text).unwrap_or_else(|_| Value::String(text.clone())));
                    if (200..300).contains(&status) {
                        return serde_json::from_str(&text).map_err(|e| ApiError::Network(format!("bad JSON: {e}")));
                    }
                    let message = serde_json::from_str::<Value>(&text)
                        .ok()
                        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
                        .unwrap_or_else(|| text.chars().take(300).collect());
                    retryable = status == 429 || status == 529 || status >= 500;
                    if retryable && attempt <= 2 {
                        let wait = retry_after.unwrap_or(1u64 << attempt).min(20);
                        tracing::warn!(status, wait, "OpenRouter API error, retrying: {message}");
                        tokio::time::sleep(Duration::from_secs(wait)).await;
                        continue;
                    }
                    ApiError::Status { status, message }
                }
                Err(e) if e.is_timeout() => {
                    record(None, json!({"error": "timeout"}));
                    ApiError::Timeout
                }
                Err(e) => {
                    record(None, json!({"error": e.to_string()}));
                    if attempt <= 2 {
                        tokio::time::sleep(Duration::from_millis(500 * attempt as u64)).await;
                        continue;
                    }
                    ApiError::Network(e.to_string())
                }
            };
            return Err(err);
        }
    }
}

/// Concatenate the text blocks of a response.
pub fn response_text(resp: &Value) -> String {
    resp["content"]
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default()
}

/// Parse the JSON produced under `output_config.format` (the first text block).
pub fn response_json(resp: &Value) -> Result<Value> {
    match resp["stop_reason"].as_str() {
        Some("refusal") => bail!("model declined the request"),
        Some("max_tokens") => bail!("response truncated (max_tokens)"),
        _ => {}
    }
    let text = response_text(resp);
    serde_json::from_str(text.trim()).map_err(|e| anyhow!("model returned invalid JSON ({e}): {text}"))
}

pub fn json_schema_format(schema: Value) -> Value {
    json!({ "type": "json_schema", "schema": schema })
}
