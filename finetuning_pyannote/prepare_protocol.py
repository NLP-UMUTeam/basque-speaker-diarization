"""Prepare segmentation annotations and preserve the release UEM regions."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import math


def copy_uem(source, destination, expected):
    observed = set()
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields or line.lstrip().startswith("#"):
            continue
        if len(fields) != 4 or fields[1] != "1":
            raise ValueError(f"Invalid release UEM: {source}")
        a, b = map(float, fields[2:])
        if not math.isfinite(a+b) or a < 0 or b <= a or fields[0] not in expected:
            raise ValueError(f"Invalid UEM region or recording: {line}")
        observed.add(fields[0])
    if observed != expected:
        raise ValueError("Release UEM must cover every prepared recording")
    shutil.copyfile(source, destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    cmd = [sys.executable, str(Path(__file__).with_name("prepare_dataset.py")), "--output-dir", str(args.output_dir)]
    for split in ("train", "dev"):
        cmd += [f"--{split}-audio-dir", str(args.data_root / split / "audio"),
                f"--{split}-rttm-dir", str(args.data_root / split / "rttm")]
    subprocess.run(cmd, check=True)
    for split, name in (("train", "train"), ("dev", "development")):
        expected = set((args.output_dir / "lists" / (name + ".lst")).read_text().split())
        copy_uem(args.data_root / split / "all.uem", args.output_dir / (name + ".uem"), expected)


if __name__ == "__main__":
    main()
