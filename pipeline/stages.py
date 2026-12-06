"""One stage graph for segmentation, contextual reranking, training and fusion."""
from pathlib import Path
import sys

from runner import Stage

ROOT = Path(__file__).resolve().parents[1]


def options(mapping, excluded=()):
    result = []
    for key, value in mapping.items():
        if key in excluded or value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(flag)
        else:
            result += [flag, ",".join(map(str, value)) if isinstance(value, list) else str(value)]
    return result


def build_stages(config, command="run", split=None, audio=None):
    if audio is not None and command != "predict":
        raise ValueError("Single-audio input is supported for predict only")
    audio = Path(audio).resolve() if audio is not None else None
    work = Path(config["work_dir"])
    data = Path(config["data_root"])
    stages = []
    planned = set()
    model = config["models"]
    runtime = config["runtime"]
    training = config["segmentation_training"]
    checkpoint = work / "segmentation/checkpoints/best.ckpt" if training["enabled"] else Path(model["segmentation_checkpoint"]) if model["segmentation_checkpoint"] else None
    models = Path(config["artifacts"]["models_dir"] or work / "supervised/train_fit/models")
    gate = Path(config["artifacts"]["gate"] or work / "ensemble/train_calibration/gate.json")

    def stage(name, script, args, output, inputs, required=()):
        if name not in planned:
            planned.add(name)
            stages.append(Stage(name, [sys.executable, str(script), *map(str, args)],
                                Path(output), list(map(Path, inputs)), list(required)))

    def prepare():
        stage("segmentation_dataset", ROOT / "finetuning_pyannote/prepare_protocol.py",
              ["--data-root", data, "--output-dir", "{output}"], work / "segmentation_dataset",
              [data / "train/audio", data / "train/rttm", data / "train/all.uem",
               data / "dev/audio", data / "dev/rttm", data / "dev/all.uem"],
              ["lists/train.lst", "lists/development.lst", "train.uem", "development.uem"])

    def finetune():
        prepare()
        stage("segmentation_train", ROOT / "finetuning_pyannote/finetuning_pyannote.py",
              ["--dataset-dir", work / "segmentation_dataset", "--train-audio-dir", data / "train/audio",
               "--dev-audio-dir", data / "dev/audio", "--output-dir", "{output}",
               *options(training, {"enabled"})], work / "segmentation",
              [work / "segmentation_dataset", data / "train/audio", data / "dev/audio"],
              ["checkpoints/best.ckpt", "training_config.json"])

    def features(part):
        supplied = config["inputs"]["features"].get(part)
        if supplied:
            return Path(supplied)
        if checkpoint is None:
            raise ValueError("Set models.segmentation_checkpoint or enable segmentation_training")
        target = work / "features" / part
        asr_enabled = config["asr"]["enabled"] and (part != "train" or config["asr"]["on_train"])
        flags = [] if asr_enabled else ["--skip-asr", "--disable-semantic-memory"]
        audio_args = ["--audio", audio] if audio else ["--audio-dir", data / part / "audio"]
        inputs = [audio or data / part / "audio", checkpoint]
        if asr_enabled and Path(model["asr"]).is_absolute():
            inputs += [Path(model["asr"]), Path(model["asr"]) / "config.json"]
        stage(part + "_features", ROOT / "rerank/rerank.py",
              ["--checkpoint", checkpoint, *audio_args, "--output-dir", "{output}",
               "--base-pipeline", model["base_pipeline"], "--asr-model", model["asr"],
               "--speaker-embedding-model", model["speaker_embedding"], "--semantic-model", model["semantic"],
               "--asr-language", config["asr"]["language"], "--asr-num-beams", "1",
               "--cache-dir", work / "cache" / part, *options(runtime), *options(config["reranking"]), *flags],
              target, inputs)
        return target

    def memory(part, semantic=False):
        supplied = config["inputs"]["memories"].get(part)
        if supplied:
            return Path(supplied), features(part) if semantic else None
        diagnostics = features(part)
        target = work / "memory" / part
        audio_args = [] if audio else ["--audio-dir", data / part / "audio"]
        stage(part + "_memory", ROOT / "hybrid/prepare_memory.py",
              ["--prediction-dir", diagnostics, *audio_args,
               "--memory-dir", "{output}", "--copy-embeddings"], target,
              [diagnostics, audio or data / part / "audio"])
        return target, diagnostics

    def fit():
        if any(config["artifacts"].values()):
            raise ValueError("fit/run writes new models; remove artifacts overrides or use evaluate/predict")
        if training["enabled"]:
            finetune()
        training_memory, _ = memory("train")
        stage("supervised_fit", ROOT / "hybrid/rerank_supervised_pipeline.py",
              ["train", "--memory-dir", training_memory, "--ref-dir", data / "train/rttm",
               "--uem", data / "train/all.uem", "--output-dir", "{output}",
               "--require-all-stages", *options(config["supervised"])], work / "supervised/train_fit",
              [training_memory, data / "train/rttm", data / "train/all.uem"], ["models/scores.json", "training_summary.json"])
        gate_options = {k: v for k, v in config["supervised"].items()
                        if k in {"threads", "regularization_c", "train_min_coverage", "train_min_purity"}}
        stage("gate_calibrate", ROOT / "hybrid/ensemble_semantic_scores.py",
              ["calibrate", "--memory-dir", training_memory, "--models-dir", models,
               "--ref-dir", data / "train/rttm", "--uem", data / "train/all.uem",
               "--output-dir", "{output}", *options(gate_options)], work / "ensemble/train_calibration",
              [training_memory, models, data / "train/rttm", data / "train/all.uem"], ["gate.json"])

    def inference(part, evaluate):
        mode = "evaluate" if evaluate else "predict"
        evaluation_memory, diagnostics = memory(part, semantic=True)
        supervised = work / "supervised" / (part + "_" + mode)
        refs = ["--ref-dir", data / part / "rttm", "--uem", data / part / "all.uem"] if evaluate else []
        gold_inputs = [data / part / "rttm", data / part / "all.uem"] if evaluate else []
        stage(part + "_supervised_" + mode, ROOT / "hybrid/rerank_supervised_pipeline.py",
              [mode, "--memory-dir", evaluation_memory, "--models-dir", models, "--output-dir", "{output}",
               "--require-all-stages", "--stages", ",".join(config["supervised"]["stages"]),
               "--threads", config["supervised"]["threads"], *refs], supervised,
              [evaluation_memory, models, *gold_inputs])
        ensemble = work / "ensemble" / (part + "_" + mode)
        stage(part + "_ensemble_" + mode, ROOT / "hybrid/ensemble_semantic_scores.py",
              [mode, "--memory-dir", evaluation_memory, "--models-dir", models,
               "--semantic-dir", diagnostics, "--scores-results-dir", supervised, "--gate", gate,
               "--output-dir", "{output}", "--threads", config["supervised"]["threads"], *refs],
              ensemble, [evaluation_memory, models, diagnostics, supervised, gate, *gold_inputs], ["summary.json"])
        chosen = config["ensemble"]["final_stage"]
        audio_args = ["--audio", audio] if audio else ["--audio-dir", data / part / "audio"]
        stage(part + "_export_" + mode, Path(__file__).parent / "export_final.py",
              ["--source-dir", ensemble / "rttm" / chosen, *audio_args,
               "--output-dir", "{output}", "--system", chosen], work / "final" / (part + "_" + mode),
              [ensemble / "rttm" / chosen, audio or data / part / "audio"], ["manifest.json"])
        if evaluate and config["official_scoring"]["enabled"]:
            toolkit = config["official_scoring"]["toolkit"]
            if not toolkit:
                raise ValueError("official_scoring.toolkit is required")
            for name in ("baseline", "semantic", "scores", "ensemble_union", "ensemble_consensus", "ensemble_gated"):
                stage(part + "_official_" + name, ROOT / "evaluation/evaluate_diarization.py",
                      ["--hyp-dir", ensemble / "rttm" / name, "--ref-dir", data / part / "rttm",
                       "--uem", data / part / "all.uem", "--challenge-repo", toolkit,
                       "--output-dir", "{output}", "--strict"], work / "official" / part / name,
                      [ensemble / "rttm" / name, *gold_inputs, Path(toolkit) / "scorelib"], ["diarization_metrics.json"])

    if command == "prepare":
        prepare()
    elif command == "finetune":
        finetune()
    elif command == "fit":
        fit()
    elif command == "evaluate":
        inference(split or "dev", True)
    elif command == "predict":
        inference("single" if audio else split or "test", False)
    elif command == "run":
        fit()
        inference("dev", True)
        inference("test", False)
    else:
        raise ValueError(f"Unknown command: {command}")
    return stages


def check_inputs(stages):
    """Check external inputs; future outputs are supplied by earlier stages."""
    outputs = [stage.output for stage in stages]
    missing = []
    for stage in stages:
        for path in stage.inputs:
            future = any(path == output or output in path.parents for output in outputs)
            if not future and not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(sorted(set(missing))))
