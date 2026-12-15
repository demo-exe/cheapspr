//! LLM integration via OpenRouter: stage-3 correction (Haiku) and the fixup agent (Opus).

pub mod openrouter;
pub mod correct;
pub mod fixup;

/// Keep user text from closing or opening the prompt's XML-style tags.
fn esc(s: &str) -> String {
    s.replace('<', "‹").replace('>', "›")
}
