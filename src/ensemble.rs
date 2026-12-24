//! Combine aligned Ancha runs without keeping several inference models resident.
use crate::runtime::residual_audio;
use ancha_audio::{
    Audio,
    decode::{DecodeOptions, decode},
    dsp::Stft,
};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, Serialize, ValueEnum, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Method {
    Avg,
    MinFft,
    MaxSpec,
    BandAvg,
}

#[derive(Debug, Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Stem {
    Vocals,
    Instrument,
}

#[derive(Deserialize)]
struct Run {
    model_id: String,
    weights_sha256: String,
    input_pcm_sha256: String,
    start_seconds: f64,
    duration_requested_seconds: Option<f64>,
    samples_per_channel: usize,
    sample_rate: u32,
    channels: usize,
    effective_config: Task,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Task {
    Mdx { task: String },
    Package { stems: Vec<String> },
}

impl Task {
    fn name(&self) -> Result<&str> {
        match self {
            Self::Mdx { task } if matches!(task.as_str(), "lead_vocals" | "all_vocals") => Ok(task),
            Self::Package { stems } => match stems.first().map(String::as_str) {
                Some("lead_vocals") => Ok("lead_vocals"),
                Some("vocals" | "instrumental") => Ok("all_vocals"),
                _ => anyhow::bail!("unknown separation task"),
            },
            _ => anyhow::bail!("unknown separation task"),
        }
    }
}

fn normalized_weights(method: Method, weights: &[f64], count: usize) -> Result<Vec<f64>> {
    ensure!(count >= 2, "need at least two separation runs");
    if method != Method::Avg {
        ensure!(weights.is_empty(), "weights require --method avg");
        return Ok(Vec::new());
    }
    if weights.is_empty() {
        return Ok(vec![1.0 / count as f64; count]);
    }
    let sum: f64 = weights.iter().sum();
    ensure!(
        weights.len() == count && weights.iter().all(|x| *x >= 0.) && sum.is_finite() && sum > 0.,
        "supply one finite nonnegative weight per run with a positive total"
    );
    Ok(weights.iter().map(|x| x / sum).collect())
}

const BINS: usize = 1025;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BandProfile {
    task: String,
    stem: String,
    models: std::collections::BTreeMap<String, Vec<f64>>,
}

impl BandProfile {
    fn normalized(mut self, ids: &[&str], task: &str, stem: &str) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.task == task && self.stem == stem,
            "profile task or stem mismatch"
        );
        ensure!(
            self.models.len() == ids.len(),
            "profile model count mismatch"
        );
        let rows = ids
            .iter()
            .map(|id| {
                let row = self
                    .models
                    .remove(*id)
                    .with_context(|| format!("missing or duplicate model {id}"))?;
                ensure!(
                    row.len() == BINS && row.iter().all(|w| w.is_finite() && *w >= 0.),
                    "expected {BINS} finite nonnegative weights for {id}"
                );
                Ok(row)
            })
            .collect::<Result<Vec<_>>>()?;
        let sums: Vec<f64> = (0..BINS)
            .map(|i| rows.iter().map(|row| row[i]).sum())
            .collect();
        ensure!(
            sums.iter().all(|s| s.is_finite() && *s > 0.),
            "uncovered frequency bin"
        );
        Ok(rows
            .iter()
            .map(|row| row.iter().zip(&sums).map(|(w, s)| (w / s) as f32).collect())
            .collect())
    }
}

fn blend(
    planes: &[&[f32]],
    method: Method,
    weights: &[f64],
    bands: &[Vec<f32>],
) -> Result<Vec<f32>> {
    let n = planes[0].len();
    if method == Method::Avg {
        let mut sum = vec![0.0f64; n];
        for (plane, w) in planes.iter().zip(weights) {
            for (dst, x) in sum.iter_mut().zip(*plane) {
                *dst += f64::from(*x) * w;
            }
        }
        return Ok(sum.into_iter().map(|x| x as f32).collect());
    }
    // Keep only two spectra per block. A full FFT of context on each side
    // preserves every contributing frame at boundaries on the original hop grid.
    const FFT: usize = 2048;
    const BLOCK: usize = 512 * 512;
    let mut stft = Stft::new(FFT, 512)?;
    let mut result = Vec::with_capacity(n);
    for start in (0..n).step_by(BLOCK) {
        let end = (start + BLOCK).min(n);
        let lo = start.saturating_sub(FFT);
        let hi = (end + FFT).min(n);
        let mut selected = stft.forward(&planes[0][lo..hi])?;
        if method == Method::BandAvg {
            let w0 = &bands[0];
            for frame in selected.data.as_chunks_mut::<BINS>().0 {
                for (z, &w) in frame.iter_mut().zip(w0) {
                    *z *= w;
                }
            }
        }
        for (index, plane) in planes.iter().enumerate().skip(1) {
            let next = stft.forward(&plane[lo..hi])?;
            match method {
                Method::MinFft => {
                    for (z, other) in selected.data.iter_mut().zip(next.data) {
                        if other.norm_sqr() < z.norm_sqr() {
                            *z = other;
                        }
                    }
                }
                Method::MaxSpec => {
                    for (z, other) in selected.data.iter_mut().zip(next.data) {
                        if other.norm_sqr() > z.norm_sqr() {
                            *z = other;
                        }
                    }
                }
                Method::BandAvg => {
                    let wi = &bands[index];
                    for (dst_frame, src_frame) in selected
                        .data
                        .as_chunks_mut::<BINS>()
                        .0
                        .iter_mut()
                        .zip(next.data.as_chunks::<BINS>().0)
                    {
                        for ((z, &other), &w) in dst_frame.iter_mut().zip(src_frame).zip(wi) {
                            *z += other * w;
                        }
                    }
                }
                Method::Avg => unreachable!(),
            }
        }
        let decoded = stft.inverse(&selected, hi - lo, false)?;
        result.extend_from_slice(&decoded[start - lo..end - lo]);
    }
    Ok(result)
}

/// Combine one stem and recompute its complement against the original PCM.
/// The first run supplies the input slice. All runs must refer to that same PCM.
pub fn ensemble(
    input: &Path,
    runs: &[PathBuf],
    output: &Path,
    stem: Stem,
    method: Method,
    weights: &[f64],
    band_weights: Option<&Path>,
) -> Result<()> {
    let weights = normalized_weights(method, weights, runs.len())?;
    ensure!(
        !output.exists(),
        "choose a new output directory for the ensemble"
    );
    let reports = runs
        .iter()
        .map(|dir| {
            let path = dir.join("run.json");
            serde_json::from_slice::<Run>(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )
            .with_context(|| format!("invalid separation report {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let first = &reports[0];
    let task = first.effective_config.name()?;
    let options = DecodeOptions {
        start_seconds: first.start_seconds,
        duration_seconds: first.duration_requested_seconds,
        ..Default::default()
    };
    let mix = ancha_audio::resample(decode(input, options)?.stereo()?, 44100)?;
    let mut hash = Sha256::new();
    for x in mix.planes.iter().flatten() {
        hash.update(x.to_le_bytes());
    }
    let digest = format!("{:x}", hash.finalize());
    let (target, other) = match stem {
        Stem::Vocals => ("vocals", "instrument"),
        Stem::Instrument => ("instrument", "vocals"),
    };
    ensure!(
        band_weights.is_some() == (method == Method::BandAvg),
        "--band-weights and --method band-avg must be used together"
    );
    let bands = if let Some(path) = band_weights {
        let profile: BandProfile = serde_json::from_slice(&fs::read(path)?)?;
        let ids: Vec<_> = reports.iter().map(|r| r.model_id.as_str()).collect();
        profile.normalized(&ids, task, target)?
    } else {
        Vec::new()
    };
    let mut tracks = Vec::new();
    let mut members = Vec::new();
    for (dir, r) in runs.iter().zip(&reports) {
        ensure!(
            r.effective_config.name()? == task,
            "cannot mix karaoke and all-vocals runs"
        );
        ensure!(
            r.input_pcm_sha256 == digest
                && r.samples_per_channel == mix.samples()
                && r.sample_rate == 44100
                && r.channels == 2,
            "input PCM mismatch for {}",
            dir.display()
        );
        let track = decode(
            &dir.join(format!("{target}.wav")),
            DecodeOptions {
                max_samples_per_channel: mix.samples(),
                ..Default::default()
            },
        )?;
        ensure!(
            track.samples() == mix.samples()
                && track.sample_rate == 44100
                && track.planes.len() == 2,
            "stem format or length mismatch for {}",
            dir.display()
        );
        tracks.push(track);
        members.push(
            serde_json::json!({"run":dir,"model_id":r.model_id,"weights_sha256":r.weights_sha256}),
        );
    }
    let planes = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|channel| {
                let ch_planes: Vec<&[f32]> = tracks
                    .iter()
                    .map(|x| x.planes[channel].as_slice())
                    .collect();
                let weights = &weights;
                let bands = &bands;
                scope.spawn(move || blend(&ch_planes, method, weights, bands))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("ensemble channel worker panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    let prediction = Audio {
        sample_rate: 44100,
        planes,
    };
    drop(tracks);
    let residual = residual_audio(&mix, &prediction)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".ancha-ensemble-")
        .tempdir_in(parent)?;
    ancha_audio::write_wav(&stage.path().join(format!("{target}.wav")), &prediction)?;
    ancha_audio::write_wav(&stage.path().join(format!("{other}.wav")), &residual)?;
    let report = serde_json::json!({
        "schema_version":1,"ancha_version":env!("CARGO_PKG_VERSION"),"task":task,
        "method":method,"weights":weights,"band_weights":bands,"members":members,"input_path":input,
        "input_pcm_sha256":digest,"samples_per_channel":mix.samples(),"sample_rate":44100,"channels":2,
        "start_seconds":first.start_seconds,"duration_requested_seconds":first.duration_requested_seconds,
        "stems":[{"name":target,"origin":"ensemble"},{"name":other,"origin":"residual"}]
    });
    fs::write(
        stage.path().join("run.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::rename(stage.path(), output).context("publish ensemble")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_average_rejects_invalid_or_unused_weights() {
        let w = normalized_weights(Method::Avg, &[1., 3.], 2).unwrap();
        assert_eq!(
            blend(&[&[0., 1.], &[1., 0.]], Method::Avg, &w, &[]).unwrap(),
            [0.75, 0.25]
        );
        for w in [
            &[0., 0.][..],
            &[1.],
            &[-1., 2.],
            &[f64::NAN, 1.],
            &[1., f64::INFINITY],
        ] {
            assert!(normalized_weights(Method::Avg, w, 2).is_err());
        }
        assert!(normalized_weights(Method::MinFft, &[1., 2.], 2).is_err());
        assert!(normalized_weights(Method::Avg, &[], 1).is_err());
    }

    #[test]
    fn spectrum_selection_retains_phase_across_block_boundaries() {
        let a: Vec<_> = (0..262_173).map(|x| (x as f32 * 0.031).sin()).collect();
        let b: Vec<_> = a.iter().map(|x| -2. * x).collect();
        for (method, expected) in [(Method::MinFft, &a), (Method::MaxSpec, &b)] {
            let result = blend(&[&a, &b], method, &[], &[]).unwrap();
            assert_eq!(result.len(), a.len());
            assert!(
                result
                    .iter()
                    .zip(expected)
                    .all(|(x, y)| (x - y).abs() < 1e-5)
            );
        }
    }

    #[test]
    fn band_profile_binds_ids_and_normalizes_every_bin() {
        let profile = || BandProfile {
            task: "all_vocals".into(),
            stem: "vocals".into(),
            models: [
                ("one".into(), vec![1.; BINS]),
                ("two".into(), vec![3.; BINS]),
            ]
            .into(),
        };
        let ids = ["two", "one"];
        let weights = profile().normalized(&ids, "all_vocals", "vocals").unwrap();
        assert_eq!(weights[0], vec![0.75; BINS]);
        let a = vec![0.125; 4099];
        let b = vec![0.625; 4099];
        let result = blend(&[&a, &b], Method::BandAvg, &[], &weights).unwrap();
        assert!(result.iter().all(|x| (x - 0.25).abs() < 1e-5));
        assert!(
            profile()
                .normalized(&["one", "one"], "all_vocals", "vocals")
                .is_err()
        );
        assert!(profile().normalized(&ids, "lead_vocals", "vocals").is_err());
        assert!(
            profile()
                .normalized(&ids, "all_vocals", "instrument")
                .is_err()
        );
        let mut invalid = profile();
        for row in invalid.models.values_mut() {
            row[500] = 0.;
        }
        assert!(invalid.normalized(&ids, "all_vocals", "vocals").is_err());
    }
}
