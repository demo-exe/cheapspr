//! Minimal MCP server (streamable HTTP, JSON responses only) that offers the fixup tools to a
//! `claude` session. It listens on a random loopback port for the duration of one fixup.

use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

pub struct ToolCall {
    pub name: String,
    pub args: Value,
    /// Tool output text and whether it is an error.
    pub reply: oneshot::Sender<(String, bool)>,
}

pub struct McpServer {
    pub url: String,
    pub token: String,
    pub calls: mpsc::Receiver<ToolCall>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for McpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Clone)]
struct Ctx {
    token: String,
    tools: Value,
    calls: mpsc::Sender<ToolCall>,
}

/// `tools` are Messages API tool definitions.
pub async fn serve(tools: &[Value]) -> Result<McpServer> {
    let mut secret = [0u8; 24];
    std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut secret)?;
    let token = hex::encode(secret);
    let tools = tools
        .iter()
        .map(|t| json!({"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}))
        .collect();
    let (tx, calls) = mpsc::channel(8);
    let app = Router::new().route("/mcp", post(rpc)).with_state(Ctx { token: token.clone(), tools, calls: tx });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/mcp", listener.local_addr()?);
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(McpServer { url, token, calls, task })
}

async fn rpc(State(ctx): State<Ctx>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    let auth = headers.get("authorization").and_then(|v| v.to_str().ok());
    if auth != Some(format!("Bearer {}", ctx.token).as_str()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let Some(id) = req.get("id") else { return StatusCode::ACCEPTED.into_response() };
    let params = &req["params"];
    let result = match req["method"].as_str().unwrap_or_default() {
        "initialize" => json!({
            "protocolVersion": params["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "cheapspr", "version": env!("CARGO_PKG_VERSION")},
        }),
        "ping" => json!({}),
        "tools/list" => json!({"tools": ctx.tools}),
        "tools/call" => {
            let (reply, answer) = oneshot::channel();
            let name = params["name"].as_str().unwrap_or_default().to_string();
            let call = ToolCall { name, args: params["arguments"].clone(), reply };
            let sent = ctx.calls.send(call).await.is_ok();
            let (text, is_error) = match answer.await {
                Ok(r) if sent => r,
                _ => ("the fixup has ended".into(), true),
            };
            json!({"content": [{"type": "text", "text": text}], "isError": is_error})
        }
        m => {
            let error = json!({"code": -32601, "message": format!("method not found: {m}")});
            return Json(json!({"jsonrpc": "2.0", "id": id, "error": error})).into_response();
        }
    };
    Json(json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lists_and_calls_tools() {
        let mut srv = serve(&[json!({"name": "t", "description": "d", "input_schema": {"type": "object"}})]).await.unwrap();
        let (url, token) = (srv.url.clone(), srv.token.clone());
        let http = crate::engine::http_client();
        let post = |auth: String, body: Value| http.post(&url).bearer_auth(auth).json(&body).send();

        let r = post("wrong".into(), json!({"id": 1, "method": "ping"})).await.unwrap();
        assert_eq!(r.status(), 401);
        let r = post(token.clone(), json!({"method": "notifications/initialized"})).await.unwrap();
        assert_eq!(r.status(), 202);
        let r: Value = post(token.clone(), json!({"id": 2, "method": "tools/list"})).await.unwrap().json().await.unwrap();
        assert_eq!(r["result"]["tools"][0]["inputSchema"]["type"], "object");

        let call = post(token, json!({"id": 3, "method": "tools/call", "params": {"name": "t", "arguments": {"a": 1}}}));
        let answer = async {
            let c = srv.calls.recv().await.unwrap();
            assert_eq!((c.name.as_str(), &c.args["a"]), ("t", &json!(1)));
            c.reply.send(("done".into(), false)).unwrap();
        };
        let (r, ()) = tokio::join!(call, answer);
        let r: Value = r.unwrap().json().await.unwrap();
        assert_eq!(r["result"]["content"][0]["text"], "done");
    }
}
