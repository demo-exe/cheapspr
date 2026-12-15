//! LLM integration: stage-3 correction (Haiku) and the fixup agent (Opus), each running either on
//! a Claude subscription (through the `claude` CLI) or on the OpenRouter API.

pub mod claude_code;
mod mcp;
pub mod openrouter;
pub mod correct;
pub mod fixup;

use crate::config::{Backend, Config};
use claude_code::ClaudeCode;
use openrouter::OpenRouter;

pub struct Llm {
    pub api: OpenRouter,
    pub claude: ClaudeCode,
}

impl Llm {
    pub fn new(cfg: &Config, http: reqwest::Client) -> Llm {
        Llm {
            api: OpenRouter::new(http, &cfg.llm.base_url, cfg.llm_key(), cfg.llm.providers.clone()),
            claude: ClaudeCode::new(&cfg.llm.claude_code, crate::config::data_dir().join("claude-code")),
        }
    }

    /// Why the backend cannot be used, or None when it can.
    pub fn unavailable(&self, backend: Backend) -> Option<&'static str> {
        match backend {
            Backend::Subscription if !self.claude.installed() => {
                Some("the `claude` CLI was not found (install Claude Code or set llm.claude_code.command)")
            }
            Backend::Api if !self.api.has_key() => Some("no OpenRouter API key (OPENROUTER_API_KEY or llm.api_key_file)"),
            _ => None,
        }
    }
}

/// Keep user text from closing or opening the prompt's XML-style tags.
fn esc(s: &str) -> String {
    s.replace('<', "‹").replace('>', "›")
}
