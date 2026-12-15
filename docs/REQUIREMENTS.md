# cheapspr — Requirements (draft v0.4)

System-wide dictation for Linux, written in Rust: speak, get text typed into the focused app.
Context-aware correction is the main feature. A user dictionary, a cross-language phonetic
search and an LLM fix the names and project terms that ASR usually gets wrong.

Status legend: **[decided]** = settled · **[assumed]** = default, open to change · **[open]** = undecided

---

## 1. Modes of operation

| Mode | Input | Output |
|---|---|---|
| CLI | microphone, or an audio file (wav/flac/ogg/mp3) for testing | text on stdout |
| GUI daemon (Linux) | microphone, toggled by hotkeys through niri | clipboard, then Ctrl+V into the focused app |
| API server | audio over HTTP | JSON transcript, OpenAI-compatible (Orca's custom endpoint, §5) |

- R1.1 One binary with subcommands: `transcribe <file>`, `listen`, `daemon` (tray + API server + RPC socket), `toggle dictate|fixup`, `dict …`, `history …`
- R1.2 The CLI can stop after any stage (`--stage asr|dict|llm`) and print what each stage did (`--explain`: dictionary candidates, the exact prompt sent to Haiku, the reply), so each stage can be tested on its own
- R1.3 Dictionary and history management commands in the CLI: `dict add`, `dict search --sounds-like "<text>"`, `dict list`, `history search`

## 2. GUI / desktop integration

- R2.1 Tray icon (StatusNotifierItem) showing state: idle / recording / processing / fixup running / error
- R2.2 Tray menu: start/stop, ASR backend picker, open dictionary, open history, quit
- R2.3 **Hotkeys go through niri** **[decided]**. A niri `binds {}` entry runs `cheapspr toggle dictate` or `cheapspr toggle fixup`, which sends an RPC message over a Unix socket (`$XDG_RUNTIME_DIR/cheapspr.sock`) to the running daemon. No hotkey code inside the app at first. Hotkey handling sits behind a trait, so a GlobalShortcuts portal backend or an X11 backend can be added later.
- R2.4 **Press to start, press again to stop** **[decided]**. A second press of the same binding stops recording and starts processing. An optional `cancel` command drops the recording.
- R2.5 Two actions:
  - **Dictate**: record, run the main pipeline (§3), paste the result.
  - **Fixup**: record a spoken *comment about the last dictation* (e.g. "no, Tomasz the administrator, not Thomas"), run the fixup pipeline (§4), and replace the earlier output.
- R2.6 Fixup replacement **[decided]**: press Shift+Left N times (N = character count of the last output) to select it, then Ctrl+V the corrected text. If the focused window changed since that dictation, don't type anything: copy to clipboard and notify.
- R2.7 Text injection on Wayland/niri: niri supports the virtual-keyboard protocol, so use `wtype`-style injection through that protocol, with `ydotool` as a fallback. Clipboard through wl-clipboard (`wl-copy`) or the data-control protocol. Save the clipboard before pasting and restore it afterwards.
- R2.8 Window context: ask niri IPC (`niri msg --json focused-window`, or the `$NIRI_SOCKET` socket directly) for the focused window's id, `app_id` and title when recording starts. Used for the per-window history (R3.12) and the focus check in R2.6.
- R2.9 Desktop notification when a stage fails or falls back to another backend
- R2.10 Live partial text while speaking: **not required** **[decided]**. Batch transcription after stop is enough.

## 3. Main dictation pipeline

```
audio ─▶ [1] ASR ─▶ [2] phonetic dictionary pass ─▶ [3] Haiku judgement ─▶ output
                                                              │
                                                              └─▶ history (SQLite)
```

### 3.1 Stage 1 — Speech recognition
- R3.1 Pluggable backends behind one trait, CPU only **[decided]**:
  - **Local**, through sherpa-onnx (Rust bindings) or ONNX Runtime directly. Candidates that cover Polish: **Parakeet TDT 0.6b v3 int8** (Orca's "recommended" pick), **Whisper large-v3-turbo**, **Nemotron 3.5 ASR streaming 0.6b**. **Default: Parakeet TDT 0.6b v3 int8** **[decided]**. The other two can be selected in config. Compare all three on real Polish/English recordings before the default is final.
  - **Remote**: any OpenAI-compatible `/v1/audio/transcriptions` endpoint (OpenAI, Groq, self-hosted faster-whisper, …)
- R3.2 Backend chosen in config, with a fallback chain
- R3.3 Keep word-level timestamps and confidences when the backend provides them, and pass low-confidence words to the later stages
- R3.4 Languages **[decided]**: Polish + English, including mixed sentences. No stage may translate.
- R3.5 Audio is deleted once processing finishes (text-only history, §6)

### 3.2 Stage 2 — Phonetic dictionary pass (most important feature) **[decided]**

The goal is to find dictionary terms that the ASR output *sounds like*, **across Polish and English**.
For example, a Polish speaker says the English acronym "VPN" and the ASR writes "wu pe en" or "we pe en". Or an English name gets spelled the Polish way.

- R3.6 **Dictionary entry** = canonical spelling, language(s), optional explicit sound-alike variants, **meaning/context note**, tags, and usage statistics. Example:
  ```toml
  [[term]]
  canonical = "VPN"
  langs = ["en", "pl"]
  sounds_like = ["VBN", "wu pe en", "we pe en"]
  context = "Virtual Private Network, the office network access"

  [[term]]
  canonical = "Tomasz"
  langs = ["pl"]
  sounds_like = ["Thomas", "Tomash"]
  context = "network administrator, maintains the VPN"
  ```
- R3.7 **Sounds-like search function**, a library API used by stage 2, the CLI (`dict search --sounds-like`) and the fixup agent's tools:
  1. **Grapheme-to-phoneme (G2P) per language** into a shared IPA-like phoneme set:
     - Polish: rule-based. Polish spelling is very regular, so hand-written rules cover it (sz, cz, rz/ż, ch/h, ó/u, ą/ę, soft consonants, final devoicing).
     - English: CMUdict lookup (embedded) for known words. Unknown words, which are mostly names and project terms (the cases that matter most), go to **espeak-ng**. Its English letter-to-sound rules took years to build and we can't easily recreate them.
     - **espeak-ng is accepted as a C dependency** **[decided]**, on condition it measurably improves quality. All G2P sits behind a `G2p` trait with two backends: `rules` (pure Rust: the Polish rules + CMUdict + a basic English fallback) and `espeak` (cargo feature, linked against libespeak-ng, used for both languages). The dictionary index stores which backend produced each phonetic key and rebuilds it when the backend changes.
     - **Quality gate**: build a test set of real misheard → intended pairs, in both languages and across languages (seeded from history once fixups exist). Measure top-1/top-5 sounds-like accuracy with each backend. espeak stays the default only if it clearly wins; otherwise the pure-Rust backend becomes the default and espeak remains optional.
     - Letter-by-letter spelling: acronyms are expanded to how the letters are said in *each* language ("VPN" → /vi pi ɛn/ (EN) and /fau pe en/ (PL)).
     - Every term is indexed under all language readings that apply.
  2. **Coarse phonetic key**: collapse similar phonemes into classes (voiced/unvoiced pairs, vowel groups, sz/ś/sh, w/v, ch/h/x, l/ł/w, …). This allows fast candidate lookup by phoneme n-grams in SQLite.
  3. **Scoring**: weighted phoneme edit distance (cheap substitutions within a class), normalised by length, giving a score from 0 to 1.
  4. **Multi-word windows**: match ASR token spans of 1–4 words against single terms (and the other way round), because ASR often splits or merges words ("v p n", "Kuber netes").
- R3.8 Stage 2 **only annotates**: for each ASR span it produces candidate terms with a score, the matched reading and the context note. It never rewrites the text. A per-term `force = true` flag allows direct replacement for things that are never ambiguous.
- R3.9 The dictionary lives in SQLite (§6) as the source of truth, with TOML import/export so it can be edited by hand. Changes take effect while the app runs.

### 3.3 Stage 3 — Haiku judgement call **[decided]**
- R3.10 Haiku makes the final call on what the user actually said, using the context. It fixes misheard words, punctuation and casing. It doesn't rephrase, answer or translate.
- R3.11 The prompt gets plenty of data:
  - the **raw ASR line** (plus low-confidence words, if available)
  - **stage-2 output**: each flagged span → candidate terms, scores, which reading matched, and the **meaning/context note** of each candidate
  - **window context**: app_id and title of the focused window
  - **recent history from the same window**: final text of up to **N = 5** previous dictations in that window (configurable, time-limited, e.g. the last 30 min)
  - the language hint (pl/en/mixed)
- R3.12 "Same window" means the same niri window id. Fall back to the same app_id when the window id is gone.
- R3.13 Structured output: corrected text plus a list of the substitutions it made, stored in history for later learning and for `--explain`
- R3.14 OpenRouter API key read from config, an environment variable or the system keyring. On timeout or error, output the stage-2 text.
- R3.15 Latency: stage 2 should take < 50 ms. Total for a 10 s utterance ≤ ~2–3 s on CPU, and well under Orca's timeout (§5)

## 4. Fixup pipeline **[decided]**

- R4.1 Triggered by the fixup hotkey. The spoken input is a *comment* on the most recent dictation, not new text.
- R4.2 Model: **Claude Opus**, running as an agent with tools:
  - **web search**: OpenRouter's `openrouter:web_search` server tool (Anthropic's native search on Claude models), to look up project names and terms
  - **history search**: full-text *and* sounds-like search over past dictations (raw, final, fixups)
  - **dictionary query**: browse and search the dictionary (by text, sounds-like, tag, recent use)
  - **dictionary write**: add terms, add sound-alike variants, edit context notes
- R4.3 Output: corrected version of the previous dictation, injected as in R2.6
- R4.4 **Learning** **[decided]**: the fixup may write to the dictionary on its own. Every change sends a **desktop notification** ("Learned: VBN → VPN") and is recorded (who, when, which dictation caused it). It can be undone with `dict log` / `dict revert`.
- R4.5 Fixup may take several seconds; the tray shows progress

## 5. Exposed API: Orca compatibility **[verified from orcad 1.4.284 source]**

- R5.1 `POST /v1/audio/transcriptions`, the format Orca's "custom OpenAI-compatible endpoint" dictation provider sends:
  - Orca takes a base URL and adds `/audio/transcriptions`, so the user enters `http://127.0.0.1:<port>/v1`
  - multipart fields: `model`, `language` (accept `languages[]` too), and `file` = `dictation.wav` (16 kHz mono, max 600 s)
  - `Authorization: Bearer <key>`
  - response: `{"text": "..."}`; errors as non-2xx with `{"error":{"message":...}}`
  - Orca's timeout is 30 s + (WAV bytes / 125) ms
- R5.2 The `model` field selects the pipeline depth (`raw`, `dict`, `full`). Unknown values mean `full`.
- R5.3 API requests have no window context, so they use a separate "api" history bucket for R3.11
- R5.4 Bound to localhost by default; optional bearer token check

## 6. Data & storage

- R6.1 SQLite database, which holds:
  - **dictionary**: terms, variants, context notes, precomputed phonetic keys and n-grams per language reading, change log
  - **history**: one row per dictation with raw ASR text, stage-2 annotations, final text, Haiku substitutions, fixups, window app_id/title/id, timestamps. FTS5 index plus a phonetic index for sounds-like search.
- R6.2 **Text only, kept forever** **[decided]**. Audio is never stored (except an optional debug flag).
- R6.3 Config at `~/.config/cheapspr/config.toml`; data at `~/.local/share/cheapspr/`

## 7. Platform & non-functional

- R7.1 **Wayland on niri first** **[decided]**. Hotkeys, injection, clipboard and window context each sit behind a trait, so other compositors, X11 and other OSes can be added without touching the pipeline.
- R7.2 Audio capture through `cpal` (PipeWire/Pulse/ALSA), 16 kHz mono resampling, VAD to trim silence
- R7.3 Privacy: with a local ASR and the LLM stages switched off, nothing leaves the machine
- R7.4 CPU only, no GPU dependency **[decided]**

---

## Open questions

None blocking.

---

## Implementation notes (v0.1, 2026-12-11)

How the requirements were implemented, and where the implementation deviates from the plan:

- **No build-time desktop dependencies.** Microphone (`pw-record`/`parecord`/`arecord`), clipboard (`wl-copy`/`wl-paste`), keys (`wtype`/`ydotool`), window info (`niri msg`) and notifications (`notify-send`) are all called as subprocesses behind small functions in `desktop.rs` / `recorder.rs`. Other compositors or X11 need only new functions there. ONNX Runtime is `dlopen`ed at runtime (`ort` with `load-dynamic`); `cheapspr models download` fetches it.
- **espeak-ng runs as an optional subprocess**, not a linked C library: same quality, no build dependency. `dictionary.g2p = "auto"` uses it when installed: CMUdict for known English words, espeak for unknown English words, rules for Polish.
- **Parakeet** uses the onnx-asr export (`istupakov/parakeet-tdt-0.6b-v3-onnx`, int8) with greedy TDT decoding in Rust. It is a different export from the sherpa-onnx files Orca downloads, but the same model. Model loading peaks at about 1.1 GB RAM; `asr.parakeet.memory = "low"` (automatic below 3 GB available) trims it slightly.
- **Fixup replacement** presses Shift+Left once per character of the previous insertion (CRLF counts as one), then pastes. If the focused niri window id differs from the one the text went into, the result goes to the clipboard instead.
- **API backend** (`backend = "api"`): **Haiku** gets structured JSON output (`output_config.format`), thinking disabled, effort low. **Opus** runs a manual tool loop: adaptive thinking, `openrouter:web_search`, strict custom tools, and optional OpenRouter model fallbacks (`fallbacks: [{model}]`). The calls go through OpenRouter's Messages API (`https://openrouter.ai/api/v1/messages`, Bearer auth). `tool_choice` is `auto`, because forced tool choice returns a 400 on Opus 5.5.
- **Subscription backend** (`backend = "subscription"`, the default for both stages) runs `claude -p` with stream-json input and output, no user settings and no session files. Haiku's output is constrained with `--json-schema`; its process is started when the recording starts, so its startup time is not added to the dictation. Opus uses the CLI's own agent loop and `WebSearch`, and reaches the other fixup tools over a loopback MCP server that exists for one fixup and needs a random bearer token. `web_search_max_uses` is only an instruction in the prompt here, not an enforced limit.
- **Latency:** the speech model is loaded when the recording starts, in case it was unloaded while idle. On the subscription backend, the daemon inserts the text as soon as Haiku has finished writing it; the list of substitutions arrives afterwards and goes into the history (`llm_text_ms` and `llm_ms` in the timings). Speech recognition runs after the recording ends: transcribing in segments split at pauses changed 3 to 7% of the words on real dictations.
- **History context** excludes dictations that a later fixup superseded.
- **Credentials:** the OpenRouter key is sent as `Authorization: Bearer`. It is read from `llm.api_key`, `llm.api_key_file` or the environment; the system keyring (R3.14) is not implemented.
- **Confirming with Enter** (`[confirm]`, off by default): for a few seconds after an insertion, depending on the word count, the dictate hotkey presses Enter instead of recording, if the niri window that got the text is still focused. `cancel` ends this early. A fixup after such an Enter goes to the clipboard, because the text was already sent.
- **Tray menu** has no ASR backend picker or history entry (R2.2). Both are available through the config file and the CLI.

### Verified without audio or a desktop
- Parakeet transcription of real speech (en/de test clips): exact output.
- Dictionary pass on mixed Polish/English text: VPN / Tomasz / Kubernetes / Grafana / Szymon cases, including inflected forms.
- OpenAI-compatible HTTP API with an Orca-shaped multipart request (json / text / error responses).
- Daemon: RPC toggle → record (fake recorder) → ASR → paste chord (terminal-aware) → clipboard restore. Fixup: agent tool loop, term learning + notification + change log, Shift+Left replacement count, clipboard fallback on focus change. These ran with stub `niri`/`wtype`/`wl-copy` scripts and stub ASR/Anthropic servers.

### Not verified yet
- `wtype` and niri behaviour, and the tray icon on an actual desktop.

Real OpenRouter responses and `pw-record` capture have been exercised.
