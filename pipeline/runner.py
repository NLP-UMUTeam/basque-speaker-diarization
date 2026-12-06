"""Run stages in isolated attempts, publishing only completed outputs."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
import uuid

from utils import identity, read_json, sha256, write_json


@dataclass
class Stage:
    name: str
    command: list[str]
    output: Path
    inputs: list[Path] = field(default_factory=list)
    required: list[str] = field(default_factory=list)


def redact(text):
    return re.sub(r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}", "[REDACTED]", text)


class Runner:
    def __init__(self, work_dir, config, resume=False):
        self.root = Path(work_dir).resolve()
        self.resume = resume
        self.config = config
        self.path = self.root / "pipeline_state.json"
        code = Path(__file__).resolve().parents[1]
        roots = ("pipeline", "finetuning_pyannote", "inference", "rerank", "hybrid", "evaluation")
        scripts = sorted(p for name in roots for p in (code / name).rglob("*.py"))
        self.signature = {"config": config, "python": sys.executable,
                          "code": {p.relative_to(code).as_posix(): sha256(p) for p in scripts}}
        if self.root.exists() and any(self.root.iterdir()):
            if not resume:
                raise ValueError(f"Work directory exists. Use --resume with the same config: {self.root}")
            if not self.path.is_file():
                raise ValueError("Existing work directory is not managed by this pipeline")
            self.state = read_json(self.path)
            if self.state["signature"] != self.signature:
                raise ValueError("Configuration, interpreter or code changed; use a new work_dir")
        else:
            if resume:
                raise ValueError("Cannot resume a pipeline that has not been started")
            self.root.mkdir(parents=True, exist_ok=True)
            self.state = {"schema": 1, "signature": self.signature, "stages": {}}
            self.save()

    def save(self):
        write_json(self.path, self.state)

    def run(self, stage):
        inputs = [identity(p) for p in stage.inputs]
        plan = {"command": stage.command, "output": str(stage.output), "inputs": inputs}
        previous = self.state["stages"].get(stage.name)
        if previous and previous.get("status") == "complete":
            if previous["plan"] != plan or previous["output_identity"] != identity(stage.output):
                raise ValueError(f"Inputs or completed outputs changed for {stage.name}; use a new work_dir")
            print(f"[reused] {stage.name}", flush=True)
            return
        if stage.output.exists():
            raise FileExistsError(f"Unregistered stage output: {stage.output}")
        attempt = self.root / ".attempts" / stage.name / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        temporary = attempt / "output"
        command = [arg.replace("{output}", str(temporary)) for arg in stage.command]
        entry = {"status": "running", "plan": plan, "attempt": str(attempt),
                 "started_utc": datetime.now(timezone.utc).isoformat()}
        self.state["stages"][stage.name] = entry
        self.save()
        print(f"[running] {stage.name}", flush=True)
        try:
            with (attempt / "stage.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace")
                for line in process.stdout:
                    cleaned = redact(line)
                    log.write(cleaned)
                    log.flush()
                    print(cleaned, end="", flush=True)
                result = process.wait()
            if result:
                raise RuntimeError(f"Stage {stage.name} failed with code {result}; log: {attempt / 'stage.log'}")
            if not temporary.is_dir():
                raise RuntimeError(f"Stage {stage.name} did not create its output directory")
            for required in stage.required:
                if not (temporary / required).exists():
                    raise RuntimeError(f"Stage {stage.name} did not produce {required}")
            if [identity(p) for p in stage.inputs] != inputs:
                raise RuntimeError(f"Inputs changed while running {stage.name}")
            stage.output.parent.mkdir(parents=True, exist_ok=True)
            temporary.replace(stage.output)
            if stage.name == "segmentation_train":
                (stage.output / "best_checkpoint.txt").write_bytes((str(stage.output / "checkpoints/best.ckpt") + "\n").encode())
            entry.update(status="complete", output_identity=identity(stage.output))
            self.save()
            print(f"[complete] {stage.name}", flush=True)
        except BaseException as error:
            entry.update(status="failed", error=redact(str(error)))
            self.save()
            raise
