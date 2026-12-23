#!/usr/bin/env python3
"""Export ugamii's v15 per-bin coefficients from a verified upstream checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

REVISION = "0d97044f42a43399af9ad942e614459dea04d317"
SOURCE_SHA256 = "2195b11b27cc59b7db0fc7f199a342331c1dfa41d8b05125e5416e9a36863956"
ORDER = ["resurrection-voc", "resurrection-2-voc", "leap-voc", "leap-xe-voc",
         "anvuew-ft1", "deux", "mel-kim-ft2"]


def verify(reference, root, binary, profile):
    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "blend"
        # Reverse CLI order to test profile binding by model_id.
        runs = [v for name in reversed(ORDER) for v in ("--run", root / name)]
        subprocess.run([binary, "ensemble", root / "synthetic.wav", *runs,
                        "--method", "band-avg", "--band-weights", profile,
                        "--output", out], check=True)
        sources = [root / name / "vocals.wav" for name in ORDER]
        expected, sr = reference["blend_vocals"](sources, Path(tmp) / "reference.wav")
        vocals, rate = sf.read(out / "vocals.wav")
        inst, _ = sf.read(out / "instrument.wav")
        mix, _ = sf.read(root / "synthetic.wav")
        assert sr == rate == 44100 and expected.shape == vocals.shape == mix.shape
        diff = expected - vocals
        error = float(np.max(np.abs(diff)))
        snr = 10 * np.log10(np.mean(expected.astype(np.float64)**2) / max(np.mean(diff**2), 1e-30))
        reconstruction = float(np.max(np.abs(inst + vocals - mix)))
        print(json.dumps(dict(max_abs=error, waveform_snr_db=float(snr),
                              reconstruction_max_abs=reconstruction), indent=2))
        if not (error < 1e-3 and snr > 50 and reconstruction < 1e-6):
            raise SystemExit("v15 waveform comparison failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=f"ugamii ensemble.py at {REVISION}")
    parser.add_argument("--output", type=Path, default=Path("models/ugamii-v15.json"))
    parser.add_argument("--verify-runs", type=Path, help="check parity-extended.py results against v15")
    parser.add_argument("--bin", default="target/release/ancha")
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("Unexpected ugamii ensemble.py checksum")
    reference = runpy.run_path(str(args.source))
    if args.verify_runs:
        verify(reference, args.verify_runs, args.bin, args.output)
        return
    weights = reference["get_ensemble_weights"]()
    if weights.shape != (len(ORDER), 1025):
        raise SystemExit("Unexpected v15 matrix shape")
    profile = {"task": "all_vocals", "stem": "vocals",
               "models": dict(zip(ORDER, weights.tolist(), strict=True))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(profile, output, allow_nan=False)


if __name__ == "__main__":
    main()
