"""Load a portable JSON configuration and reject credentials in saved plans."""
from copy import deepcopy
import os
from pathlib import Path
import re

from utils import read_json

DEFAULTS = {
    "models": {"base_pipeline": "pyannote/speaker-diarization-3.1", "segmentation_checkpoint": None,
               "asr": "HiTZ/whisper-large-v3-eu", "speaker_embedding": "pyannote/wespeaker-voxceleb-resnet34-LM",
               "semantic": "sentence-transformers/LaBSE"},
    "runtime": {"device": "auto", "segmentation_batch_size": 8, "embedding_batch_size": 32,
                "asr_batch_size": 8, "semantic_batch_size": 8},
    "asr": {"enabled": True, "on_train": False, "language": "eu"},
    "reranking": {"audio_weight": .75, "semantic_weight": .15, "temporal_weight": .05,
                  "baseline_weight": .05, "ambiguity_margin": .08, "rerank_min_gain": .02, "max_audio_drop": .03},
    "supervised": {"stages": ["baseline", "scores", "embeddings", "recluster", "vbx"], "threads": 1},
    "ensemble": {"final_stage": "ensemble_union"},
    "segmentation_training": {"enabled": False, "max_epochs": 30, "batch_size": 2,
                              "learning_rate": .0001, "precision": "32",
                              "pretrained_repo": "HiTZ/pyannote-segmentation-3.0-RTVE",
                              "pretrained_checkpoint_file": "seg_CONF.ckpt", "pretrained_local_checkpoint": None},
    "inputs": {"features": {}, "memories": {}},
    "artifacts": {"models_dir": None, "gate": None},
    "official_scoring": {"enabled": False, "toolkit": None},
}
SUPER_OPTIONS = {"stages", "threads", "top_k", "max_audio_drop", "min_target_seconds", "strict_profiles",
                 "min_reference_seconds", "max_reference_seconds", "reference_margin", "references",
                 "min_references", "train_min_coverage", "train_min_purity", "regularization_c",
                 "min_cluster_seconds", "max_cluster_seconds", "max_cluster_turns", "plda_dim",
                 "plda_shrinkage", "vbx_fa", "vbx_fb", "vbx_loop_probability", "vbx_iterations"}


def load_config(path):
    path = Path(path).expanduser().resolve()
    supplied = read_json(path)
    if not isinstance(supplied, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = set(DEFAULTS) | {"data_root", "work_dir"}
    def reject_secrets(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in {"hf_token", "github_token", "password", "access_token"}:
                    raise ValueError("Keep credentials in environment variables, not the config")
                reject_secrets(child)
        elif isinstance(value, list):
            for child in value:
                reject_secrets(child)
        elif isinstance(value, str) and re.search(r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}", value):
            raise ValueError("A configuration value appears to contain a credential")
    reject_secrets(supplied)
    if set(supplied) - allowed:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(set(supplied) - allowed)))
    config = deepcopy(DEFAULTS)
    for key, value in supplied.items():
        if key in DEFAULTS:
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            permitted = SUPER_OPTIONS if key == "supervised" else set(DEFAULTS[key])
            if set(value) - permitted:
                raise ValueError(f"Unknown {key} options: {sorted(set(value) - permitted)}")
            config[key].update(value)
        else:
            config[key] = value
    def location(value):
        if value is None:
            return None
        expanded = os.path.expandvars(str(value))
        if re.search(r"\$\{?\w+", expanded):
            raise ValueError(f"Undefined environment variable in path: {value}")
        p = Path(expanded).expanduser()
        return str((p if p.is_absolute() else path.parent / p).resolve())
    for key in ("data_root", "work_dir"):
        if not config.get(key):
            raise ValueError(f"Missing {key}")
        config[key] = location(config[key])
    for key in config["inputs"]:
        if not isinstance(config["inputs"][key], dict) or set(config["inputs"][key]) - {"train", "dev", "test"}:
            raise ValueError(f"inputs.{key} maps train/dev/test to existing directories")
        config["inputs"][key] = {split: location(p) for split, p in config["inputs"][key].items()}
    for key in config["artifacts"]:
        config["artifacts"][key] = location(config["artifacts"][key])
    config["models"]["segmentation_checkpoint"] = location(config["models"]["segmentation_checkpoint"])
    config["segmentation_training"]["pretrained_local_checkpoint"] = location(config["segmentation_training"]["pretrained_local_checkpoint"])
    config["official_scoring"]["toolkit"] = location(config["official_scoring"]["toolkit"])
    # HF model IDs remain IDs; absolute/local checkpoint paths are resolved.
    for key in ("asr", "speaker_embedding", "semantic"):
        value = config["models"][key]
        if value.startswith((".", "~", "/")) or (len(value) > 1 and value[1] == ":"):
            config["models"][key] = location(value)
    if config["ensemble"]["final_stage"] not in {"baseline", "semantic", "scores", "ensemble_union", "ensemble_consensus", "ensemble_gated"}:
        raise ValueError("Invalid final ensemble stage")
    stages = config["supervised"]["stages"]
    if not isinstance(stages, list) or not stages or set(stages) - {"baseline", "scores", "embeddings", "recluster", "vbx"}:
        raise ValueError("Invalid supervised stages")
    if "scores" not in stages:
        raise ValueError("The ensemble requires the supervised scores expert")
    if (Path(config["work_dir"]) == Path(config["data_root"])
            or Path(config["work_dir"]) in Path(config["data_root"]).parents
            or Path(config["data_root"]) in Path(config["work_dir"]).parents):
        raise ValueError("Use a separate work_dir outside the dataset root")
    return config
