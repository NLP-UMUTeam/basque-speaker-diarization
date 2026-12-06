"""Small reproducibility helpers; no ML frameworks are imported here."""
import hashlib
import json
from pathlib import Path
import uuid


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    return {"path": str(path), "files": [
        [p.name if path.is_file() else p.relative_to(path).as_posix(), p.stat().st_size,
         sha256(p) if p.suffix.lower() in {".json", ".csv", ".uem", ".rttm", ".py", ".txt", ".yml", ".lst"}
         else p.stat().st_mtime_ns] for p in files]}
