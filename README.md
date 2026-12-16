# cheapspr

Context-aware dictation for Linux (Wayland/niri first), written in Rust. You speak, and the text
appears in whatever app is focused. A personal dictionary, matched by sound across Polish and
English, plus Claude, fix the names and project terms that speech recognition usually gets wrong.

```
mic / file ─▶ [1] ASR ─▶ [2] phonetic dictionary ─▶ [3] Claude Haiku ─▶ paste into focused app
               Parakeet      "wu pe en" ≈ VPN          decides from context     + history (SQLite)
               (local) or    "Thomas"   ≈ Tomasz       what was really said
               Whisper API   + meaning notes

fixup key ─▶ spoken comment ("nie Thomas, tylko Tomasz") ─▶ Claude Opus agent
             (history search, dictionary, web search) ─▶ replaces the last dictation, learns the term
```

Requirements and design decisions are in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

## Install

```sh
cargo build --release            # or: cargo build --release --no-default-features   (no tray)
cp target/release/cheapspr ~/.local/bin/
cheapspr models download       # ONNX Runtime 1.32 + Parakeet TDT 0.6b v3 int8 (~690 MB, checksummed)
cheapspr config init           # writes ~/.config/cheapspr/config.toml
cheapspr doctor                # checks tools, model, credentials
```

Runtime tools (Arch / Debian package names in parentheses):

| tool | for | package |
|---|---|---|
| `pw-record` (or `parecord` / `arecord`) | microphone | pipewire / pipewire-bin |
| `wtype` (or `ydotool`) | paste keystroke, fixup selection | wtype |
| `wl-copy`, `wl-paste` | clipboard | wl-clipboard |
| `niri` | focused-window context | niri |
| `notify-send` | notifications | libnotify / libnotify-bin |
| `espeak-ng` *(optional)* | better pronunciation of unknown English words | espeak-ng |

Nothing is linked at build time: all of these are called as subprocesses, and ONNX Runtime is
loaded at runtime. That means there are no `-dev` packages to install.

### Claude access

Correction and fixup each choose how they reach Claude, with `backend` under `[llm.correct]` and
`[llm.fixup]`:

* `"subscription"` (default) uses your Claude plan through the local
  [Claude Code](https://code.claude.com) CLI. Install `claude` and log in once. To use a long-lived
  token instead of that login, save the output of `claude setup-token` in a file and point
  `llm.claude_code.oauth_token_file` at it. The calls count towards the plan's usage limits. They
  ignore your Claude Code settings, hooks, MCP servers and CLAUDE.md files, and API keys in the
  environment.
* `"api"` uses [OpenRouter](https://openrouter.ai)'s Anthropic-compatible Messages API, billed per
  token. Set `OPENROUTER_API_KEY`, or put the key in a file and point `llm.api_key_file` at it.

Models are written as OpenRouter slugs (`anthropic/claude-haiku-5.5`) for both. There is no automatic
switch between backends. If the correction backend fails, dictation still works (ASR plus forced
dictionary replacements). `cheapspr doctor` shows which backend each stage uses and whether it is ready.

## Use with niri

Run the daemon (e.g. `spawn-at-startup "cheapspr" "daemon"` in niri's config, or the systemd unit
below) and bind two keys:

```kdl
binds {
    Mod+Space       { spawn "cheapspr" "toggle" "dictate"; }
    Mod+Shift+Space { spawn "cheapspr" "toggle" "fixup"; }
    Mod+Escape      { spawn "cheapspr" "cancel"; }
}
```

Press once to start recording and again to stop. A short rising beep marks the start, a falling one
the stop, and a double low beep a cancel (`[sounds]` in the config). Then:

* **dictate**: transcribe → dictionary → Haiku → paste into the focused window (Ctrl+V, or
  Ctrl+Shift+V for terminals listed in `output.terminal_app_ids`). The clipboard is restored afterwards.
* **fixup**: speak a comment about the last dictation ("the second word is Kubernetes",
  "nie Thomas tylko Tomasz, administrator VPN", "remove the last sentence"). Opus researches the terms
  (your history, your dictionary, web search), fixes the text, and replaces the previous paste by
  selecting it with Shift+Left. If you switched windows or sent the text with Enter in the meantime,
  the fixed text goes to the clipboard instead. New terms it learns go into the dictionary, with a
  notification.

With `[confirm] enabled = true`, the dictate key can also send what you dictated: for a few seconds
after inserting text (longer for longer texts) the next press types Enter instead of recording. It only does
so while the same window is focused, which requires niri. The tray icon changes while this is possible, a single high
beep marks the Enter, and a single low beep means the time is over and the key records again.
`cheapspr cancel` ends it early, without a beep.

The tray icon shows idle / recording / processing / confirm with Enter / error. Its menu has Dictate, Fixup, Cancel,
Edit dictionary, Open config and Quit. It needs a StatusNotifierItem host (waybar's `tray` module,
for example).

systemd user unit (`~/.config/systemd/user/cheapspr.service`):

```ini
[Unit]
Description=cheapspr dictation daemon
PartOf=graphical-session.target
After=graphical-session.target

[Service]
ExecStart=%h/.local/bin/cheapspr daemon
Restart=on-failure
Environment=CHEAPSPR_LOG=info

[Install]
WantedBy=graphical-session.target
```

## The dictionary

The dictionary is the main lever on accuracy. Each term has a canonical spelling, optional known
mishearings, and a **context note** that Haiku uses to decide whether a sound-alike is meant.

```sh
cheapspr dict add VPN -c "Virtual Private Network, the office network access" --tag infra
cheapspr dict add Tomasz -c "network administrator, maintains the VPN" --lang pl
cheapspr dict add Kubernetes -l "kuber netes" -c "container orchestration"
cheapspr dict search --sounds-like "wu pe en"     # 0.88  VPN
cheapspr dict match "spotkanie o wu pe en z tomasem"
cheapspr dict phonemes "VPN"                       # Pl /fawpɛɛn/   En /vipiɛn/
cheapspr dict import terms.toml                    # add or extend many terms at once
cheapspr dict edit                                 # $EDITOR on the TOML view
cheapspr dict log                                  # every change, incl. ones the fixup agent made
cheapspr dict revert 17                            # undo one change
```

`dictionaries/programming.toml` is an optional starter set of programming words that Parakeet often
mishears and Haiku does not repair by itself (kubectl, Postgres, stdin, regex, ...). Load it with
`cheapspr dict import dictionaries/programming.toml`. An import only adds: terms you already have keep
their note, mishearings and tags.

The SQLite database is the source of truth. `cheapspr dict` and `cheapspr history` run in the daemon;
without a daemon, or when it uses another data directory, they open the database themselves. After an
update, restart the daemon before using them. `~/.local/share/cheapspr/dictionary.toml` is an
editable view: the daemon applies edits within about 2 seconds ("Edit dictionary" in the tray
opens it). `force = true` on a term replaces strong matches directly, without asking the LLM.

How the sound matching works: every word is converted to sounds (Polish by spelling rules, English
via the CMU pronouncing dictionary, plus rules or espeak-ng for unknown words). Acronyms are also
read letter by letter in both languages (V-P-N = "fau-pe-en" / "vee-pee-en"). Groups of 1–4
recognized words are then compared to every reading of every term, with an edit distance in which
similar sounds (p/b, sz/ś/sh, w/v, ł/w, vowels) are cheap to swap. This is why "Thomas" ≈ Tomasz,
"grafanę" ≈ Grafana, "kuber netes" ≈ Kubernetes and "VBN" ≈ VPN.

### Suggestion scores

cheapspr records whether each suggestion ended up in the text, separately for every pair of heard
words and term. Every dictation in which Haiku rejects "work" → Orca lowers that pair's score by 0.03,
until it is below `dictionary.threshold` and no longer suggested. "ork" → Orca is not affected. Accepted
suggestions raise the score again, and fixups count more than Haiku's choice. Teaching a
mishearing (`dict add Orca -l work`) clears its score. Terms with `force = true` are not scored, and
neither are dictations made with the CLI.

```sh
cheapspr dict pairs                    # counts and score of every pair
cheapspr dict reset-pairs Orca work    # suggest "work" → Orca again (without "work": all pairs of Orca)
```

A database without scores gets them from its stored dictations when it is first opened.

### Finding terms with Claude Code

`skills/cheapspr-harvest` is a Claude Code skill that looks for terms in what you wrote or dictated to
Claude Code in a project and in past corrections, checks which ones the recognizer gets wrong, and adds
those you approve. The collecting script runs locally, but what it prints (words with short excerpts of
your messages) becomes part of your Claude Code session. Link it, then run `/cheapspr-harvest` in a project:

```sh
ln -s "$PWD/skills/cheapspr-harvest" ~/.claude/skills/
```

## Testing without a microphone

```sh
cheapspr transcribe recording.wav --explain        # all stages, explained on stderr
cheapspr transcribe recording.wav --stage asr      # ASR only (also: dict)
cheapspr correct "deploy na kuber netes" --explain # text stages only
cheapspr fixup "nie Thomas tylko Tomasz"           # fix the latest dictation with a typed comment
cheapspr listen                                    # mic → stdout (Enter to stop)
cheapspr history search --sounds-like "grafana"
```

## Debug capture

On by default (`[debug]` in the config). Every dictation and fixup gets a folder in
`~/.local/share/cheapspr/debug/<timestamp>-<kind>/` with:

* `audio.wav`: the recorded input, before silence trimming
* `NN-llm.json`: each LLM exchange in call order. For the API: request, response, status, latency and
  provider (retries get their own file). For the subscription: the events of the `claude` session
* `result.json` (or `error.json`): window context, ASR text, dictionary candidates, LLM output, timings
* `delivery.json` (daemon only): target window, inserted text, and whether it was pasted or copied

`cheapspr.log` in the same directory gets the log at `debug.log_filter` level, whatever the console
verbosity. `--explain` prints the folder of the run. Folders older than `debug.keep_days` (14) are
deleted at startup.

## OpenAI-compatible API (Orca)

The daemon (or `cheapspr serve` on its own) listens on `127.0.0.1:8765`:

* `POST /v1/audio/transcriptions`: multipart `file`, `model`, `language`, `response_format`
  (json, text, verbose_json, srt, vtt). `model` selects the depth: `raw` (ASR only), `dict`, or
  `full` (default, anything else).
* `GET /v1/models`, `GET /health`

In Orca, choose the **custom OpenAI-compatible endpoint** dictation provider with base URL
`http://127.0.0.1:8765/v1`, any model name (e.g. `full`) and any key. If you set `server.api_key`,
use that key. API dictations share their own history bucket for context.

## Configuration

See [config.example.toml](config.example.toml). Highlights:

* `asr.backend = "openai"` plus `asr.openai.base_url` to use remote Whisper (Groq, OpenAI,
  faster-whisper-server…). `asr.fallback = ["openai"]` makes it a fallback for local Parakeet.
* `asr.parakeet.memory = "low"` for machines with little RAM.
* `dictionary.threshold` (default 0.72) controls how eager the sound matcher is.
* `llm.correct.backend` / `llm.fixup.backend`: `"subscription"` or `"api"`, see [Claude access](#claude-access).
* `llm.correct.history_items` / `history_window_minutes`: how much same-window history Haiku sees.
* `llm.fixup.auto_learn`, `web_search`, `effort`.
* `output.method = "type"` types the text instead of pasting it; `"clipboard"` only copies it.

## Layout

```
src/
  main.rs        CLI
  engine.rs      pipeline orchestration, history context, fixup toolbox
  asr/           parakeet.rs (ONNX Runtime, TDT greedy decoding), openai.rs (remote)
  commands.rs    `dict` and `history` commands, run by the daemon
  dict.rs        dictionary + phonetic index + TOML view
  pairs.rs       scores of suggestions, from what the final text kept
  llm/           correct.rs (Haiku), fixup.rs (Opus agent), openrouter.rs (Messages API client),
                 claude_code.rs (subscription via the claude CLI), mcp.rs (fixup tools for it)
  daemon.rs      RPC socket, record/process state machine, delivery
  desktop.rs     niri / wl-clipboard / wtype / ydotool / notify-send
  recorder.rs    pw-record / parecord / arecord capture
  server.rs      OpenAI-compatible HTTP API
  tray.rs        StatusNotifierItem tray (feature "tray")
  db.rs          SQLite schema: terms, term_log, term_pairs, dictations (+FTS5)
dictionaries/    Starter terms to import
skills/          Claude Code skill that finds dictionary terms
crates/phonetics cross-language G2P + sounds-like matching (pure Rust, embedded CMUdict)
```

## Third-party components

Speech recognition uses [Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
by NVIDIA, in the [ONNX export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) by
istupakov. Both are licensed under CC-BY-4.0 and are downloaded separately.

English pronunciations come from the CMU Pronouncing Dictionary, see
[its license](crates/phonetics/data/CMUDICT-LICENSE).

## License

[MIT](LICENSE)
