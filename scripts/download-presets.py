#!/usr/bin/env python3
"""Download selected original RoFormer checkpoints; no Python packages needed."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def fetch(name, entry):
    target = ROOT / "models" / f"{name}.ckpt"
    target.parent.mkdir(exist_ok=True)
    part = target.with_suffix(".ckpt.part")
    path = target if target.exists() else part
    if path == part:
        subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", entry["url"],
                        "-o", str(path)], check=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Checksum mismatch: {path}")
    if path == part:
        part.rename(target)
    print(f"{name}  {target}  {entry['license']}")


def main():
    presets = json.loads((ROOT / "configs/extended-presets.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("presets", nargs="+", choices=sorted(presets))
    for name in parser.parse_args().presets:
        fetch(name, presets[name])


if __name__ == "__main__":
    main()
