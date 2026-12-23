use ancha::ensemble::{Method, Stem, ensemble};
use ancha_audio::{
    Audio,
    decode::{DecodeOptions, decode},
    write_wav,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;

#[test]
fn blend_validates_the_mix_task_and_wav_then_publishes_complement() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path();
    let input = path.join("source.wav");
    let runs = [path.join("first"), path.join("second")];
    let out = path.join("blended");
    let audio = |sample| Audio {
        sample_rate: 44100,
        planes: vec![vec![sample; 2049]; 2],
    };
    write_wav(&input, &audio(0.75)).unwrap();
    let mut hash = Sha256::new();
    for _ in 0..4098 {
        hash.update(0.75_f32.to_le_bytes());
    }
    let digest = format!("{:x}", hash.finalize());
    let report = |index: usize, task: serde_json::Value| {
        let run = json!({
            "model_id":"test","weights_sha256":"a".repeat(64),
            "input_pcm_sha256":digest,"start_seconds":0.0,
            "samples_per_channel":2049,"sample_rate":44100,"channels":2,
            "effective_config":task
        });
        fs::write(runs[index].join("run.json"), run.to_string()).unwrap();
    };
    for dir in &runs {
        fs::create_dir(dir).unwrap();
    }
    report(0, json!({"stems":["lead_vocals","karaoke_mix"]}));
    report(1, json!({"task":"all_vocals"}));
    let combine = || {
        ensemble(
            &input,
            &runs,
            &out,
            Stem::Instrument,
            Method::Avg,
            &[1., 3.],
            None,
        )
    };
    write_wav(&runs[0].join("instrument.wav"), &audio(0.125)).unwrap();
    let other = runs[1].join("instrument.wav");
    write_wav(&other, &audio(0.375)).unwrap();
    assert!(combine().unwrap_err().to_string().contains("karaoke"));
    report(1, json!({"task":"lead_vocals"}));
    write_wav(&input, &audio(0.5)).unwrap();
    assert!(combine().unwrap_err().to_string().contains("PCM mismatch"));
    write_wav(&input, &audio(0.75)).unwrap();
    let mut wrong = audio(0.375);
    wrong.sample_rate = 48000;
    write_wav(&other, &wrong).unwrap();
    assert!(combine().is_err());
    assert!(!out.exists());
    write_wav(&other, &audio(0.375)).unwrap();
    combine().unwrap();
    assert!(combine().is_err());
    let read = |file: &str| decode(&out.join(file), DecodeOptions::default()).unwrap();
    assert_eq!(read("instrument.wav").planes, audio(0.3125).planes);
    assert_eq!(read("vocals.wav").planes, audio(0.4375).planes);
    let log: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(log["task"], "lead_vocals");
    assert_eq!(log["weights"], json!([0.25, 0.75]));
}

#[cfg(feature = "convert")]
#[test]
fn named_checkpoint_conversion_rejects_wrong_weights_before_creating_output() {
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("bad.ckpt");
    fs::write(&ckpt, b"wrong checkpoint").unwrap();
    let output = tmp.path().join("new");
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_ancha"))
        .arg("convert")
        .arg(ckpt)
        .args(["--preset", "bs-karaoke-anvuew", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("checksum mismatch"));
    assert!(!output.exists());
}
