"""Export only final per-recording RTTMs with coverage and content hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True, type=Path)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio-dir", type=Path)
    inputs.add_argument("--audio", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--system", required=True)
    args = p.parse_args()
    if args.audio and not args.audio.is_file():
        raise FileNotFoundError(args.audio)
    audio_ids = {args.audio.stem} if args.audio else {f.stem for f in args.audio_dir.iterdir() if f.suffix.lower() == ".wav"}
    files = sorted(args.source_dir.glob("*.rttm"))
    if not audio_ids or {f.stem for f in files} != audio_ids:
        raise ValueError("Final RTTMs must cover exactly the input WAV recording IDs")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    records = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if len(fields) != 10 or fields[0] != "SPEAKER" or fields[1] != path.stem:
                raise ValueError(f"Invalid RTTM recording identity: {path}:{number}")
        records.append({"recording_id": path.stem, "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    args.output_dir.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, args.output_dir / path.name)
    (args.output_dir / "manifest.json").write_bytes((json.dumps({"system": args.system, "files": records}, indent=2)+"\n").encode())
    print(f"Exported {len(records)} final RTTM files to {args.output_dir}")


if __name__ == "__main__":
    main()
