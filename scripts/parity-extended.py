#!/usr/bin/env python3
"""CPU waveform regression using real local weights and a synthetic stereo signal."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default="target/release/ancha")
    parser.add_argument("--output", type=Path, default=Path("outputs/check"))
    parser.add_argument("models", nargs="+", help="preset IDs or classic MDX .onnx filenames")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    presets = json.loads(Path("configs/extended-presets.json").read_text())
    presets.update({"leap-xe-voc": {}, "deux": {}})
    # Harmonic stack, vibrato, stereo chirps and reproducible noise, no song data.
    n = 22050
    t = np.arange(n) / 44100
    phase = 2 * np.pi * 185 * t + 0.7 * np.sin(2 * np.pi * 6 * t)
    center = sum(0.12 * np.sin(k * phase) / k for k in range(1, 13))
    signal = np.stack([center + 0.06 * np.cos(2 * np.pi * (f + 650 * t) * t)
                       for f in (340, 520)], axis=1)
    signal += np.random.default_rng(42).normal(0, 0.01, signal.shape)
    clip = out / "synthetic.wav"
    sf.write(clip, signal, 44100, subtype="FLOAT")
    for name in args.models:
        if Path(name).name != name or (name not in presets and Path(name).suffix != ".onnx"):
            parser.error(f"unknown preset {name}")
        print(f"Testing {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            package = Path(tmp) / "package"
            result = out / name
            if name in presets:
                ckpt = Path("models") / f"{name}.ckpt"
                config = ["--config", "configs/deux.json"] if name == "deux" else []
                subprocess.run([args.bin, "convert", ckpt, "--preset", name, "--output", package, *config],
                               check=True, stdout=subprocess.DEVNULL)
                flags = ["--chunk-samples", str(n), "--overlap", "1"]
                verify = ["scripts/verify_parity.py", "--reference", "NO_TRACK/reference",
                          "--checkpoint", ckpt, "--package", package]
            else:
                package = Path("models") / name
                flags = []
                verify = ["scripts/verify_mdx.py", "--uvr-source", "NO_TRACK/reference/uvr",
                          "--model", package]
            subprocess.run([args.bin, "separate", clip, "--model", package, "--backend", "cpu",
                            "--output", result, *flags], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, *verify, "--input", clip, "--rust-output", result,
                            "--report", out / f"{name}.json", "--threads", "4"], check=True)


if __name__ == "__main__":
    main()
