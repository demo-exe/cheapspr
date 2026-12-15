//! Audio helpers: decode files/bytes to 16 kHz mono f32, resample, WAV encode, silence trim.

use std::io::Cursor;
use std::path::Path;

use anyhow::{anyhow, Context, Result};

pub const SAMPLE_RATE: u32 = 16_000;

/// Mono 16 kHz audio, samples in [-1, 1].
#[derive(Debug, Clone, Default)]
pub struct Audio {
    pub samples: Vec<f32>,
}

impl Audio {
    pub fn duration_secs(&self) -> f32 {
        self.samples.len() as f32 / SAMPLE_RATE as f32
    }

    pub fn from_s16le(bytes: &[u8]) -> Audio {
        let samples = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
            .collect();
        Audio { samples }
    }

    pub fn rms(&self) -> f32 {
        rms(&self.samples)
    }
}

fn rms(s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt()
}

pub fn decode_file(path: &Path) -> Result<Audio> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
    decode_bytes(&bytes, ext.as_deref())
}

/// Decode any supported container (wav, flac, ogg/vorbis, mp3) to 16 kHz mono.
pub fn decode_bytes(bytes: &[u8], ext_hint: Option<&str>) -> Result<Audio> {
    // Fast path for WAV (what Orca and our own recorder produce).
    if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        if let Ok(a) = decode_wav(bytes) {
            return Ok(a);
        }
    }
    decode_symphonia(bytes, ext_hint)
}

fn decode_wav(bytes: &[u8]) -> Result<Audio> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.saturating_sub(1) as u32)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    Ok(Audio { samples: to_16k_mono(&interleaved, channels, spec.sample_rate) })
}

fn decode_symphonia(bytes: &[u8], ext_hint: Option<&str>) -> Result<Audio> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let mut hint = Hint::new();
    if let Some(e) = ext_hint {
        hint.with_extension(e);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| anyhow!("unsupported or corrupt audio: {e}"))?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| anyhow!("no audio track"))?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("track has no audio codec parameters"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!("no decoder: {e}"))?;
    let track_id = track.id;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut buf: Vec<f32> = Vec::new();
    let mut rate = 0u32;
    let mut channels = 1usize;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(_)) => break,
            Err(e) => return Err(anyhow!("demux error: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(ab) => {
                rate = ab.spec().rate();
                channels = ab.spec().channels().count().max(1);
                buf.resize(ab.samples_interleaved(), 0.0);
                ab.copy_to_slice_interleaved(&mut buf);
                interleaved.extend_from_slice(&buf);
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("decode error: {e}")),
        }
    }
    if rate == 0 {
        return Err(anyhow!("no audio decoded"));
    }
    Ok(Audio { samples: to_16k_mono(&interleaved, channels, rate) })
}

fn to_16k_mono(interleaved: &[f32], channels: usize, rate: u32) -> Vec<f32> {
    let mono: Vec<f32> = if channels <= 1 {
        interleaved.to_vec()
    } else {
        interleaved.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
    };
    resample(&mono, rate, SAMPLE_RATE)
}

/// Windowed-sinc resampler (Blackman window). Good enough for speech recognition.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).floor() as usize;
    // Cutoff relative to the input rate; lower when downsampling to avoid aliasing.
    let cutoff = if ratio < 1.0 { ratio * 0.95 } else { 0.95 };
    let half_taps: i64 = 16;
    let half_width = (half_taps as f64 / cutoff).ceil() as i64;
    let mut out = Vec::with_capacity(out_len);
    for n in 0..out_len {
        let t = n as f64 / ratio; // position in input samples
        let center = t.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - half_width + 1)..=(center + half_width) {
            if k < 0 || k as usize >= input.len() {
                continue;
            }
            let x = t - k as f64;
            let sinc_arg = x * cutoff;
            let sinc = if sinc_arg.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * sinc_arg).sin() / (std::f64::consts::PI * sinc_arg)
            };
            let wpos = (x / half_width as f64 + 1.0) / 2.0; // 0..1 across the window
            if !(0.0..=1.0).contains(&wpos) {
                continue;
            }
            let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * wpos).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * wpos).cos();
            let c = sinc * w;
            acc += input[k as usize] as f64 * c;
            wsum += c;
        }
        out.push(if wsum.abs() > 1e-9 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

/// Encode 16 kHz mono as 16-bit PCM WAV bytes.
pub fn encode_wav(audio: &Audio) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).expect("wav header");
        for s in &audio.samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            w.write_sample(v).expect("wav write");
        }
        w.finalize().expect("wav finalize");
    }
    cur.into_inner()
}

/// Trim leading/trailing silence using a simple energy gate, keeping some padding.
pub fn trim_silence(audio: &Audio) -> Audio {
    let frame = (SAMPLE_RATE / 50) as usize; // 20 ms
    if audio.samples.len() < frame * 5 {
        return audio.clone();
    }
    let energies: Vec<f32> = audio.samples.chunks(frame).map(rms).collect();
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise = sorted[sorted.len() / 10];
    let peak = sorted[sorted.len() - 1];
    let thr = (noise * 3.0).max(0.008).min(peak * 0.5);
    let first = energies.iter().position(|&e| e > thr);
    let last = energies.iter().rposition(|&e| e > thr);
    match (first, last) {
        (Some(f), Some(l)) => {
            let pad = 15; // 300 ms
            let start = f.saturating_sub(pad) * frame;
            let end = ((l + 1 + pad) * frame).min(audio.samples.len());
            Audio { samples: audio.samples[start..end].to_vec() }
        }
        _ => Audio { samples: Vec::new() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip() {
        let a = Audio { samples: (0..16000).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect() };
        let bytes = encode_wav(&a);
        let b = decode_bytes(&bytes, Some("wav")).unwrap();
        assert_eq!(b.samples.len(), a.samples.len());
        assert!((a.samples[100] - b.samples[100]).abs() < 1e-3);
    }

    #[test]
    fn resample_length_and_tone() {
        let from = 48_000;
        let tone: Vec<f32> = (0..from).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / from as f32).sin()).collect();
        let out = resample(&tone, from, 16_000);
        assert_eq!(out.len(), 16_000);
        let r = rms(&out[1000..15000]);
        assert!((r - 0.707).abs() < 0.05, "rms {r}");
    }

    #[test]
    fn trim_removes_silence() {
        let mut s = vec![0.0f32; 16000];
        s.extend((0..16000).map(|i| (i as f32 * 0.1).sin() * 0.3));
        s.extend(vec![0.0f32; 16000]);
        let t = trim_silence(&Audio { samples: s });
        assert!(t.samples.len() < 30000 && t.samples.len() > 16000);
    }
}
