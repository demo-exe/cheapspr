//! Local NVIDIA Parakeet TDT (0.6b v3) through ONNX Runtime.
//!
//! Uses the onnx-asr export (`istupakov/parakeet-tdt-0.6b-v3-onnx`):
//! `nemo128.onnx` (log-mel preprocessor), `encoder-model[.int8].onnx`,
//! `decoder_joint-model[.int8].onnx`, `vocab.txt`. Decoding is greedy TDT.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use ort::session::Session;
use ort::value::Tensor;

use crate::audio::{Audio, SAMPLE_RATE};

/// TDT duration bins of parakeet-tdt models.
const DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];
const MAX_SYMBOLS_PER_STEP: usize = 10;
/// Audio longer than this is split into chunks at quiet points.
const MAX_CHUNK_SECS: f32 = 60.0;

static ORT_ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> = OnceLock::new();

fn environment(dylib: Option<&Path>) -> Result<&'static ort::environment::Environment> {
    let r = ORT_ENV.get_or_init(|| {
        let builder = match dylib {
            Some(p) => ort::init_from(p).map_err(|e| format!("loading ONNX Runtime from {}: {e}", p.display()))?,
            None => ort::init_from("libonnxruntime.so").map_err(|e| {
                format!("loading ONNX Runtime (libonnxruntime.so) failed: {e}. Run `cheapspr models download` or set asr.parakeet.onnxruntime")
            })?,
        };
        builder.with_name("cheapspr").build().map_err(|e| e.to_string())
    });
    r.as_ref().map_err(|e| anyhow!("{e}"))
}

pub struct Parakeet {
    preproc: Session,
    encoder: Session,
    decoder: Session,
    vocab: Vec<String>,
    blank: usize,
    enc_in: [String; 2],
    enc_out: [String; 2],
    state_shapes: [Vec<i64>; 2],
}

fn pick(dir: &Path, names: &[&str]) -> Result<PathBuf> {
    for n in names {
        let p = dir.join(n);
        if p.exists() {
            return Ok(p);
        }
    }
    bail!("none of {:?} found in {} (run `cheapspr models download`)", names, dir.display())
}

fn load_vocab(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    let mut entries: Vec<(usize, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let (tok, id) = line.rsplit_once(' ').ok_or_else(|| anyhow!("bad vocab line {line:?}"))?;
        entries.push((id.parse()?, tok.to_string()));
    }
    let n = entries.iter().map(|e| e.0).max().unwrap_or(0) + 1;
    let mut v = vec![String::new(); n];
    for (i, t) in entries {
        v[i] = t;
    }
    Ok(v)
}

impl Parakeet {
    pub fn load(model_dir: &Path, dylib: Option<&Path>, threads: usize, memory: &str) -> Result<Parakeet> {
        let env = environment(dylib)?;
        let threads = if threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
        } else {
            threads
        };
        let low_memory = match memory {
            "low" => true,
            "normal" => false,
            _ => mem_available_mb().map(|m| m < 3072).unwrap_or(false),
        };
        let open = |p: PathBuf| -> Result<Session> {
            let e = |err: ort::Error<ort::session::builder::SessionBuilder>| anyhow!("{err}");
            let mut b = Session::builder(env)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(threads)
                .map_err(e)?
                // Input length varies per utterance, so memory patterns only waste memory.
                .with_memory_pattern(false)
                .map_err(e)?;
            if low_memory {
                b = b
                    .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
                    .map_err(e)?
                    .with_prepacking(false)
                    .map_err(e)?;
            }
            let s = b.commit_from_file(&p).map_err(|err| anyhow!("loading {}: {err}", p.display()))?;
            Ok(s)
        };
        tracing::info!(low_memory, "loading parakeet from {}", model_dir.display());
        let preproc = open(pick(model_dir, &["nemo128.onnx"])?)?;
        let encoder = open(pick(model_dir, &["encoder-model.int8.onnx", "encoder-model.onnx"])?)?;
        let decoder = open(pick(model_dir, &["decoder_joint-model.int8.onnx", "decoder_joint-model.onnx"])?)?;
        let vocab = load_vocab(&pick(model_dir, &["vocab.txt"])?).context("reading vocab.txt")?;
        let blank = vocab.iter().position(|t| t == "<blk>").unwrap_or(vocab.len() - 1);

        let names = |s: &Session, out: bool| -> Vec<String> {
            let o = if out { s.outputs() } else { s.inputs() };
            o.iter().map(|x| x.name().to_string()).collect()
        };
        let ei = names(&encoder, false);
        let eo = names(&encoder, true);
        if ei.len() < 2 || eo.len() < 2 {
            bail!("unexpected encoder signature: inputs {ei:?} outputs {eo:?}");
        }
        let di = names(&decoder, false);
        for need in ["encoder_outputs", "targets", "target_length", "input_states_1", "input_states_2"] {
            if !di.iter().any(|n| n == need) {
                bail!("decoder_joint model lacks input {need:?} (has {di:?})");
            }
        }
        let state_shape = |name: &str| -> Vec<i64> {
            decoder
                .inputs()
                .iter()
                .find(|o| o.name() == name)
                .and_then(|o| match o.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } => {
                        Some(shape.iter().map(|&d| if d < 0 { 1 } else { d }).collect::<Vec<i64>>())
                    }
                    _ => None,
                })
                .filter(|s| s.len() == 3)
                .unwrap_or_else(|| vec![2, 1, 640])
        };
        let state_shapes = [state_shape("input_states_1"), state_shape("input_states_2")];
        tracing::info!(threads, vocab = vocab.len(), blank, ?state_shapes, "parakeet loaded");
        Ok(Parakeet {
            preproc,
            encoder,
            decoder,
            vocab,
            blank,
            enc_in: [ei[0].clone(), ei[1].clone()],
            enc_out: [eo[0].clone(), eo[1].clone()],
            state_shapes,
        })
    }

    pub fn transcribe(&mut self, audio: &Audio) -> Result<String> {
        let mut parts = Vec::new();
        for chunk in split_long(&audio.samples) {
            if chunk.len() < (SAMPLE_RATE as usize) / 10 {
                continue;
            }
            let t = self.transcribe_chunk(chunk)?;
            if !t.is_empty() {
                parts.push(t);
            }
        }
        Ok(parts.join(" "))
    }

    fn transcribe_chunk(&mut self, samples: &[f32]) -> Result<String> {
        let e = |err: ort::Error| anyhow!("onnx: {err}");
        // 1. features
        let n = samples.len();
        let wav = Tensor::from_array((vec![1i64, n as i64], samples.to_vec())).map_err(e)?;
        let wav_len = Tensor::from_array((vec![1i64], vec![n as i64])).map_err(e)?;
        let (feats, feat_shape, feat_len) = {
            let out = self
                .preproc
                .run(ort::inputs!["waveforms" => wav, "waveforms_lens" => wav_len])
                .map_err(e)?;
            let (shape, data) = out["features"].try_extract_tensor::<f32>().map_err(e)?;
            let (_, lens) = out["features_lens"].try_extract_tensor::<i64>().map_err(e)?;
            (data.to_vec(), shape.iter().copied().collect::<Vec<i64>>(), lens[0])
        };
        // 2. encoder
        let feats_t = Tensor::from_array((feat_shape, feats)).map_err(e)?;
        let len_t = Tensor::from_array((vec![1i64], vec![feat_len])).map_err(e)?;
        let (enc, d_model, t_len, enc_len) = {
            let out = self
                .encoder
                .run(ort::inputs![self.enc_in[0].as_str() => feats_t, self.enc_in[1].as_str() => len_t])
                .map_err(e)?;
            let (shape, data) = out[self.enc_out[0].as_str()].try_extract_tensor::<f32>().map_err(e)?;
            let (_, lens) = out[self.enc_out[1].as_str()].try_extract_tensor::<i64>().map_err(e)?;
            if shape.len() != 3 {
                bail!("unexpected encoder output rank {:?}", shape);
            }
            (data.to_vec(), shape[1] as usize, shape[2] as usize, lens[0] as usize)
        };
        // enc is [1, D, T]; frame t = enc[d * T + t]
        let frames = enc_len.min(t_len);
        let frame = |t: usize| -> Vec<f32> { (0..d_model).map(|d| enc[d * t_len + t]).collect() };

        // 3. greedy TDT decoding
        let mut state1 = vec![0f32; self.state_shapes[0].iter().product::<i64>() as usize];
        let mut state2 = vec![0f32; self.state_shapes[1].iter().product::<i64>() as usize];
        let mut tokens: Vec<usize> = Vec::new();
        let mut t = 0usize;
        let mut emitted = 0usize;
        let vocab_n = self.vocab.len();
        while t < frames {
            let prev = *tokens.last().unwrap_or(&self.blank) as i32;
            let enc_t = Tensor::from_array((vec![1i64, d_model as i64, 1], frame(t))).map_err(e)?;
            let tgt = Tensor::from_array((vec![1i64, 1], vec![prev])).map_err(e)?;
            let tgt_len = Tensor::from_array((vec![1i64], vec![1i32])).map_err(e)?;
            let s1 = Tensor::from_array((self.state_shapes[0].clone(), state1.clone())).map_err(e)?;
            let s2 = Tensor::from_array((self.state_shapes[1].clone(), state2.clone())).map_err(e)?;
            let (logits, ns1, ns2) = {
                let out = self
                    .decoder
                    .run(ort::inputs![
                        "encoder_outputs" => enc_t,
                        "targets" => tgt,
                        "target_length" => tgt_len,
                        "input_states_1" => s1,
                        "input_states_2" => s2
                    ])
                    .map_err(e)?;
                let (_, l) = out["outputs"].try_extract_tensor::<f32>().map_err(e)?;
                let (_, a) = out["output_states_1"].try_extract_tensor::<f32>().map_err(e)?;
                let (_, b) = out["output_states_2"].try_extract_tensor::<f32>().map_err(e)?;
                (l.to_vec(), a.to_vec(), b.to_vec())
            };
            if logits.len() < vocab_n {
                bail!("decoder output too small: {} < vocab {}", logits.len(), vocab_n);
            }
            let token = argmax(&logits[..vocab_n]);
            let step = if logits.len() >= vocab_n + DURATIONS.len() {
                DURATIONS[argmax(&logits[vocab_n..vocab_n + DURATIONS.len()])]
            } else {
                0
            };
            if token != self.blank {
                state1 = ns1;
                state2 = ns2;
                tokens.push(token);
                emitted += 1;
            }
            if step > 0 {
                t += step;
                emitted = 0;
            } else if token == self.blank || emitted >= MAX_SYMBOLS_PER_STEP {
                t += 1;
                emitted = 0;
            }
        }
        Ok(self.detokenize(&tokens))
    }

    fn detokenize(&self, tokens: &[usize]) -> String {
        let mut s = String::new();
        for &t in tokens {
            let piece = &self.vocab[t];
            if piece.starts_with("<") && piece.ends_with('>') {
                continue;
            }
            s.push_str(&piece.replace('\u{2581}', " "));
        }
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

fn mem_available_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb / 1024)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Split long audio into <= MAX_CHUNK_SECS pieces, cutting at the quietest 100 ms window
/// in the last 15 seconds of each chunk.
fn split_long(samples: &[f32]) -> Vec<&[f32]> {
    let max = (MAX_CHUNK_SECS * SAMPLE_RATE as f32) as usize;
    if samples.len() <= max {
        return vec![samples];
    }
    let win = SAMPLE_RATE as usize / 10;
    let mut out = Vec::new();
    let mut start = 0;
    while samples.len() - start > max {
        let search_from = start + max - 15 * SAMPLE_RATE as usize;
        let mut best = start + max;
        let mut best_e = f32::INFINITY;
        let mut p = search_from;
        while p + win <= start + max {
            let e: f32 = samples[p..p + win].iter().map(|x| x * x).sum();
            if e < best_e {
                best_e = e;
                best = p + win / 2;
            }
            p += win / 2;
        }
        out.push(&samples[start..best]);
        start = best;
    }
    out.push(&samples[start..]);
    out
}
