#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import gc
import time
import csv
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from pyannote.audio import Inference, Model, Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pyannote.core import Annotation, Segment
from speaker_features import write_speaker_embedding_sidecar

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class SpeakerMemory:
    """Causal memory: only information from earlier high-confidence turns."""
    semantic_centroid: Optional[np.ndarray] = None
    semantic_count: int = 0
    last_end: Optional[float] = None
    recent_utterances: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tuned pyannote diarization + Basque Whisper ASR + "
            "memory-augmented context-aware speaker reranking."
        )
    )

    # Base diarization
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--base-pipeline",
        default="pyannote/speaker-diarization-3.1",
    )

    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path)
    inputs.add_argument("--audio-dir", type=Path)

    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")

    # Never hard-code a Hugging Face token in the script.
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--segmentation-batch-size", type=int, default=32)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--no-progress", action="store_true")

    speakers = parser.add_argument_group("speaker constraints")
    speakers.add_argument("--num-speakers", type=int)
    speakers.add_argument("--min-speakers", type=int)
    speakers.add_argument("--max-speakers", type=int)

    # ASR
    asr = parser.add_argument_group("ASR")
    asr.add_argument("--skip-asr", action="store_true",
                     help="Skip Silero/Whisper and automatically disable semantic memory; text outputs are empty.")
    asr.add_argument(
        "--asr-model",
        default="HiTZ/whisper-large-v3-eu",
    )
    asr.add_argument(
        "--asr-language",
        default="eu",
        help="Whisper language code. Set empty string to disable forcing it.",
    )
    asr.add_argument("--asr-chunk-length-s", type=float, default=30.0)
    asr.add_argument("--asr-batch-size", type=int, default=8)
    asr.add_argument("--asr-num-beams", type=int, default=1,
                     help="Explicit decoding beam count; 1 reduces alignment memory.")
    asr.add_argument("--asr-max-new-tokens", type=int, default=440,
                     help="Generation limit per region; may truncate unusually dense speech.")
    asr.add_argument(
        "--asr-device",
        choices=("same", "cpu", "cuda"),
        default="same",
    )

    # VAD before Whisper
    vad = parser.add_argument_group("VAD")
    vad.add_argument(
        "--disable-vad",
        action="store_true",
        help="Disable Silero VAD and send the full audio to Whisper.",
    )
    vad.add_argument(
        "--vad-threshold",
        type=float,
        default=0.50,
        help="Silero speech probability threshold.",
    )
    vad.add_argument(
        "--vad-min-speech-ms",
        type=int,
        default=250,
        help="Minimum speech duration in milliseconds.",
    )
    vad.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=500,
        help="Minimum silence duration used to split regions.",
    )
    vad.add_argument(
        "--vad-speech-pad-ms",
        type=int,
        default=200,
        help="Padding added before/after each speech region.",
    )
    vad.add_argument(
        "--vad-max-speech-s",
        type=float,
        default=25.0,
        help="Maximum duration of one VAD region.",
    )

    # Acoustic speaker memory
    memory = parser.add_argument_group("speaker/acoustic memory")
    memory.add_argument(
        "--speaker-embedding-model",
        default="pyannote/wespeaker-voxceleb-resnet34-LM",
    )
    memory.add_argument(
        "--seed-min-duration",
        type=float,
        default=1.0,
        help="Prefer segments at least this long when building speaker centroids.",
    )
    memory.add_argument(
        "--candidate-top-k",
        type=int,
        default=3,
        help="Rerank only the K most acoustically plausible speakers (+ baseline speaker).",
    )

    # Semantic memory
    semantic = parser.add_argument_group("semantic memory")
    semantic.add_argument(
        "--semantic-model",
        default="sentence-transformers/LaBSE",
        help="Sentence embedding model used as the text-memory encoder (Basque supported by default).",
    )
    semantic.add_argument(
        "--semantic-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    semantic.add_argument("--semantic-batch-size", type=int, default=32)
    semantic.add_argument(
        "--semantic-ema",
        type=float,
        default=0.85,
        help="EMA decay for each speaker's semantic memory.",
    )
    semantic.add_argument(
        "--semantic-min-chars",
        type=int,
        default=3,
        help="Ignore extremely short ASR text when updating semantic memory.",
    )
    semantic.add_argument(
        "--history-size",
        type=int,
        default=8,
        help="Number of recent utterances retained for diagnostics.",
    )
    semantic.add_argument(
        "--disable-semantic-memory",
        action="store_true",
    )

    # Fusion/reranking
    rerank = parser.add_argument_group("context-aware reranking")
    rerank.add_argument(
        "--ambiguity-margin",
        type=float,
        default=0.08,
        help=(
            "Only rerank when baseline-speaker acoustic score minus the best "
            "alternative is below this threshold."
        ),
    )
    rerank.add_argument("--audio-weight", type=float, default=0.75)
    rerank.add_argument("--semantic-weight", type=float, default=0.15)
    rerank.add_argument("--temporal-weight", type=float, default=0.05)
    rerank.add_argument("--baseline-weight", type=float, default=0.05)
    rerank.add_argument(
        "--temporal-tau",
        type=float,
        default=15.0,
        help="Seconds controlling decay of the speaker recency prior.",
    )
    rerank.add_argument(
        "--rerank-min-gain",
        type=float,
        default=0.02,
        help="Minimum fused-score gain required to change the baseline speaker.",
    )
    rerank.add_argument(
        "--max-audio-drop",
        type=float,
        default=0.03,
        help=(
            "A context-based correction cannot choose a speaker whose acoustic "
            "score is more than this amount below the baseline speaker."
        ),
    )
    rerank.add_argument(
        "--memory-update-margin",
        type=float,
        default=0.04,
        help=(
            "For ambiguous turns, update semantic memory only when the final "
            "fused decision beats the runner-up by at least this amount."
        ),
    )
    rerank.add_argument(
        "--memory-min-duration",
        type=float,
        default=0.35,
    )
    rerank.add_argument(
        "--disable-temporal-prior",
        action="store_true",
    )

    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Cache expensive features; reranking parameters can change freely.")
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.skip_asr:
        args.disable_semantic_memory = True
        print("ASR skipped: semantic memory disabled; text outputs will be empty.", flush=True)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    if args.audio is not None and not args.audio.is_file():
        raise FileNotFoundError(args.audio)

    if args.audio_dir is not None and not args.audio_dir.is_dir():
        raise NotADirectoryError(args.audio_dir)

    if not args.hf_token:
        raise RuntimeError(
            "HF token is required by the pyannote pipeline. "
            "Export HF_TOKEN or pass --hf-token."
        )

    if args.segmentation_batch_size < 1 or args.embedding_batch_size < 1:
        raise ValueError("Pyannote batch sizes must be >= 1.")

    if args.asr_batch_size < 1 or args.semantic_batch_size < 1:
        raise ValueError("ASR/semantic batch sizes must be >= 1.")
    if args.asr_num_beams < 1 or args.asr_max_new_tokens < 1:
        raise ValueError("ASR beam count and token limit must be >= 1")

    if not 0.0 < args.vad_threshold < 1.0:
        raise ValueError("--vad-threshold must be between 0 and 1.")
    if args.vad_min_speech_ms < 0:
        raise ValueError("--vad-min-speech-ms must be >= 0.")
    if args.vad_min_silence_ms < 0:
        raise ValueError("--vad-min-silence-ms must be >= 0.")
    if args.vad_speech_pad_ms < 0:
        raise ValueError("--vad-speech-pad-ms must be >= 0.")
    if args.vad_max_speech_s <= 0:
        raise ValueError("--vad-max-speech-s must be > 0.")

    if args.candidate_top_k < 1:
        raise ValueError("--candidate-top-k must be >= 1.")

    if not 0.0 <= args.semantic_ema < 1.0:
        raise ValueError("--semantic-ema must be in [0, 1).")

    if args.temporal_tau <= 0:
        raise ValueError("--temporal-tau must be > 0.")

    values = (args.num_speakers, args.min_speakers, args.max_speakers)
    if any(value is not None and value < 1 for value in values):
        raise ValueError("Speaker counts must be >= 1.")

    if args.num_speakers is not None and (
        args.min_speakers is not None or args.max_speakers is not None
    ):
        raise ValueError(
            "--num-speakers cannot be combined with "
            "--min-speakers/--max-speakers."
        )

    if (
        args.min_speakers is not None
        and args.max_speakers is not None
        and args.min_speakers > args.max_speakers
    ):
        raise ValueError("--min-speakers cannot exceed --max-speakers.")

    weights = (
        args.audio_weight,
        0.0 if args.disable_semantic_memory else args.semantic_weight,
        0.0 if args.disable_temporal_prior else args.temporal_weight,
        args.baseline_weight,
    )
    if any(weight < 0 for weight in weights):
        raise ValueError("Fusion weights must be >= 0.")
    if sum(weights) <= 0:
        raise ValueError("At least one fusion weight must be > 0.")


# ---------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------

def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")

    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_child_device(name: str, main_device: torch.device) -> torch.device:
    if name == "same":
        return main_device
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    raise ValueError(name)


def collect_audio(args: argparse.Namespace) -> tuple[list[Path], Path | None]:
    if args.audio is not None:
        return [args.audio.resolve()], None

    root = args.audio_dir.resolve()
    iterator = root.rglob("*") if args.recursive else root.glob("*")
    files = sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not files:
        raise RuntimeError(f"No supported audio files found in {root}.")

    return files, root


def speaker_kwargs(args: argparse.Namespace) -> dict[str, int]:
    if args.num_speakers is not None:
        return {"num_speakers": args.num_speakers}

    kwargs: dict[str, int] = {}
    if args.min_speakers is not None:
        kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers is not None:
        kwargs["max_speakers"] = args.max_speakers
    return kwargs


def destination_prefix(
    audio: Path,
    output_dir: Path,
    input_root: Path | None,
) -> Path:
    relative_parent = (
        Path() if input_root is None else audio.parent.relative_to(input_root)
    )
    directory = output_dir / relative_parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory / audio.stem


def path_with_tag(prefix: Path, tag: str, suffix: str) -> Path:
    return prefix.parent / f"{prefix.name}{tag}{suffix}"


def unit_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(vector, dtype=np.float32)
    return vector / norm


def cosine01(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.5

    a = unit_vector(a)
    b = unit_vector(b)
    if not np.any(a) or not np.any(b):
        return 0.5

    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return 0.5 * (cosine + 1.0)


def json_scores(scores: dict[str, float]) -> dict[str, float]:
    return {speaker: round(float(score), 6) for speaker, score in scores.items()}


# ---------------------------------------------------------------------
# Fine-tuned pyannote diarization
# ---------------------------------------------------------------------

def load_finetuned_pipeline(
    args: argparse.Namespace,
    device: torch.device,
) -> Pipeline:
    installed = importlib.metadata.version("pyannote.audio")
    major = int(installed.split(".")[0])
    if major not in (3, 4):
        raise RuntimeError(f"Unsupported pyannote.audio version: {installed}; use 3.x or 4.x")
    if args.base_pipeline == "pyannote/speaker-diarization-community-1" and major < 4:
        raise RuntimeError("community-1 requires the pyannote.audio 4.x environment used for your checkpoint")
    print(f"Loading base pipeline: {args.base_pipeline}", flush=True)

    token_name = "token" if "token" in inspect.signature(Pipeline.from_pretrained).parameters else "use_auth_token"
    pipeline = Pipeline.from_pretrained(
        args.base_pipeline,
        **{token_name: args.hf_token},
    )
    if pipeline is None:
        raise RuntimeError(f"Could not load {args.base_pipeline}.")

    if not hasattr(pipeline, "_segmentation"):
        raise RuntimeError(
            "Expected a pyannote speaker diarization pipeline with a segmentation component."
        )

    expected = pipeline._segmentation.model.specifications

    print(f"Loading fine-tuned checkpoint: {args.checkpoint}", flush=True)
    model = Model.from_pretrained(str(args.checkpoint.resolve()), map_location="cpu")
    if model is None:
        raise RuntimeError(f"Could not load checkpoint {args.checkpoint}.")

    actual = model.specifications
    if isinstance(expected, tuple) or isinstance(actual, tuple):
        raise RuntimeError("Expected a single-task segmentation checkpoint")
    for field_name in ("powerset", "classes", "powerset_max_classes"):
        left, right = getattr(expected, field_name, None), getattr(actual, field_name, None)
        if field_name == "classes":
            left = len(left) if left is not None else None
            right = len(right) if right is not None else None
        if left != right:
            raise RuntimeError(f"Incompatible segmentation {field_name}: base={left}, checkpoint={right}")

    duration = float(model.specifications.duration)
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Invalid segmentation checkpoint duration")
    model.eval()
    step_ratio = float(pipeline.segmentation_step)

    # Replace only segmentation. The base pipeline's embedding/clustering
    # configuration and tuned hyperparameters remain unchanged.
    pipeline.segmentation_model = model
    pipeline._segmentation = Inference(
        model,
        duration=duration,
        step=step_ratio * duration,
        skip_aggregation=True,
        batch_size=args.segmentation_batch_size,
    )
    pipeline.embedding_batch_size = args.embedding_batch_size
    pipeline.to(device)

    print(
        f"Pyannote ready on {device}: duration={duration:.2f}s, "
        f"segmentation_batch={args.segmentation_batch_size}, "
        f"embedding_batch={args.embedding_batch_size}",
        flush=True,
    )
    return pipeline


def run_diarization(
    pipeline: Pipeline,
    audio: Path,
    args: argparse.Namespace,
    kwargs: dict[str, int],
) -> Annotation:
    # Avoid reopening/decoding the source file for every embedding window.
    waveform, sample_rate = pipeline._segmentation.model.audio(str(audio))
    file = {
        "uri": audio.stem,
        "waveform": waveform,
        "sample_rate": sample_rate,
    }

    if args.no_progress:
        output = pipeline(file, **kwargs)
    else:
        with ProgressHook() as hook:
            output = pipeline(file, hook=hook, **kwargs)

    if hasattr(output, "speaker_diarization"):
        annotation = output.speaker_diarization
    else:
        annotation = output

    return annotation


def rows_from_annotation(annotation: Annotation) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for segment, track, speaker in annotation.itertracks(yield_label=True):
        rows.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "duration": float(segment.end - segment.start),
                "track": str(track),
                "baseline_speaker": str(speaker),
                "final_speaker": str(speaker),
                "transcript": "",
                "overlap": False,
                "audio_embedding": None,
                "semantic_embedding": None,
            }
        )

    rows.sort(key=lambda row: (row["start"], row["end"], row["baseline_speaker"]))
    mark_overlaps(rows)
    return rows


def mark_overlaps(rows: list[dict[str, Any]]) -> None:
    """Mark segments that overlap another segment assigned to a different speaker."""
    for i, row in enumerate(rows):
        for j in range(i + 1, len(rows)):
            other = rows[j]
            if other["start"] >= row["end"]:
                break
            overlap = min(row["end"], other["end"]) - max(
                row["start"], other["start"]
            )
            if (
                overlap > 1e-4
                and row["baseline_speaker"] != other["baseline_speaker"]
            ):
                row["overlap"] = True
                other["overlap"] = True


# ---------------------------------------------------------------------
# ASR: HiTZ/whisper-large-v3-eu
# ---------------------------------------------------------------------

def _whisper_eos_token_id(tokenizer: Any, generation_config: Any = None) -> int:
    """Use an integer EOS for Whisper timestamp masking, including custom exports.

    Prefer the canonical token from the tokenizer loaded alongside the model.
    """
    from operator import index

    value = getattr(tokenizer, "eos_token_id", None)
    if value is None:
        value = getattr(generation_config, "eos_token_id", None)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Whisper timestamps require a single EOS token ID; got {value!r}")
        value = value[0]
    try:
        eos_token_id = index(value)
    except TypeError as exc:
        raise ValueError(f"Whisper EOS token ID must be an integer; got {value!r}") from exc
    if isinstance(value, bool) or eos_token_id < 0:
        raise ValueError(f"Invalid Whisper EOS token ID: {value!r}")
    return int(eos_token_id)


def load_asr_pipeline(
    args: argparse.Namespace,
    device: torch.device,
):
    try:
        from transformers import (
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
            pipeline as hf_pipeline,
        )
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for ASR. "
            "Install it with: pip install -U transformers accelerate"
        ) from exc

    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(
        f"Loading ASR model: {args.asr_model} on {device} ({dtype})",
        flush=True,
    )

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.asr_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    processor = AutoProcessor.from_pretrained(args.asr_model)
    eos_token_id = _whisper_eos_token_id(processor.tokenizer, model.generation_config)
    # Generic generation permits multiple EOS IDs, but Whisper timestamp masking
    # uses EOS as a slice bound and needs the tokenizer's single canonical ID.
    for config in (model.config, model.generation_config):
        config.eos_token_id = eos_token_id
    model.to(device)
    model.eval()

    pipe = hf_pipeline(
        task="automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=device,
    )
    # Pipelines keep a separate copy of the generation configuration.
    pipe.generation_config.eos_token_id = eos_token_id
    return pipe


def load_vad_model(args: argparse.Namespace) -> Any:
    """Load Silero VAD once and keep it on CPU."""
    if args.disable_vad:
        print("Silero VAD disabled.", flush=True)
        return None

    try:
        from silero_vad import load_silero_vad
    except ImportError as exc:
        raise RuntimeError(
            "silero-vad is required. Install with: pip install -U silero-vad"
        ) from exc

    print("Loading Silero VAD on CPU...", flush=True)
    model = load_silero_vad()
    try:
        model.to(torch.device("cpu"))
    except Exception:
        pass
    return model


def detect_vad_regions(
    audio: Path,
    vad_model: Any,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Detect speech at 16 kHz and keep timestamps on the original time axis."""
    try:
        from silero_vad import get_speech_timestamps, read_audio
    except ImportError as exc:
        raise RuntimeError(
            "silero-vad is required. Install with: pip install -U silero-vad"
        ) from exc

    sampling_rate = 16000
    waveform = read_audio(str(audio), sampling_rate=sampling_rate)

    kwargs = {
        "sampling_rate": sampling_rate,
        "threshold": args.vad_threshold,
        "min_speech_duration_ms": args.vad_min_speech_ms,
        "min_silence_duration_ms": args.vad_min_silence_ms,
        "speech_pad_ms": args.vad_speech_pad_ms,
        "max_speech_duration_s": args.vad_max_speech_s,
        "return_seconds": False,
    }

    try:
        timestamps = get_speech_timestamps(
            waveform,
            vad_model,
            **kwargs,
        )
    except TypeError:
        # Older Silero versions may not support max_speech_duration_s.
        kwargs.pop("max_speech_duration_s", None)
        timestamps = get_speech_timestamps(
            waveform,
            vad_model,
            **kwargs,
        )

    regions: list[dict[str, Any]] = []
    for item in timestamps:
        start_sample = int(item["start"])
        end_sample = int(item["end"])
        if end_sample <= start_sample:
            continue
        regions.append(
            {
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start": start_sample / sampling_rate,
                "end": end_sample / sampling_rate,
            }
        )

    return waveform, regions


def _whisper_call(
    asr_pipe: Any,
    audio_input: Any,
    args: argparse.Namespace,
    *,
    allow_chunking: bool,
) -> Any:
    call_kwargs: dict[str, Any] = {
        "return_timestamps": "word",
        "batch_size": min(args.asr_batch_size, getattr(args, "_effective_asr_batch_size", args.asr_batch_size)),
    }

    if allow_chunking and args.asr_chunk_length_s > 0:
        call_kwargs["chunk_length_s"] = args.asr_chunk_length_s

    call_kwargs["generate_kwargs"] = {
        "num_beams": args.asr_num_beams,
        "max_new_tokens": args.asr_max_new_tokens,
        # Also normalize the per-call config used by the timestamp processor.
        "eos_token_id": _whisper_eos_token_id(
            asr_pipe.tokenizer, getattr(asr_pipe, "generation_config", None)
        ),
    }
    if args.asr_language:
        call_kwargs["generate_kwargs"].update(language=args.asr_language, task="transcribe")

    # HF preprocessing may pop keys from dictionaries. Preserve pristine inputs.
    def fresh_inputs(value):
        if isinstance(value, list):
            return [fresh_inputs(item) for item in value]
        return dict(value) if isinstance(value, dict) else value

    oom = False
    try:
        with torch.inference_mode():
            return asr_pipe(fresh_inputs(audio_input), **call_kwargs)
    except torch.OutOfMemoryError:
        if not isinstance(audio_input, list) or len(audio_input) <= 1:
            raise
        oom = True
    # Retry outside the handler so the failed generation's traceback is released.
    if oom:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        middle = len(audio_input) // 2
        reduced_args = argparse.Namespace(**vars(args))
        reduced_args.asr_batch_size = min(args.asr_batch_size, max(middle, len(audio_input)-middle))
        print(f"ASR out of memory: splitting {len(audio_input)} regions into smaller batches", flush=True)
        results = (_whisper_call(asr_pipe, audio_input[:middle], reduced_args, allow_chunking=allow_chunking)
                   + _whisper_call(asr_pipe, audio_input[middle:], reduced_args, allow_chunking=allow_chunking))
        args._effective_asr_batch_size = min(reduced_args.asr_batch_size,
            getattr(reduced_args, "_effective_asr_batch_size", reduced_args.asr_batch_size))
        return results


def _extract_words(
    result: dict[str, Any],
    offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []

    for chunk in result.get("chunks", []) or []:
        timestamp = chunk.get("timestamp")
        token = str(chunk.get("text", "")).strip()

        if not token or not timestamp or len(timestamp) != 2:
            continue

        start, end = timestamp
        if start is None or end is None:
            continue

        words.append(
            {
                "start": float(start) + offset_s,
                "end": float(end) + offset_s,
                "text": token,
            }
        )

    return words


def transcribe_audio(
    asr_pipe: Any,
    audio: Path,
    args: argparse.Namespace,
    vad_model: Any = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, float]]]:
    """
    VAD -> Whisper.

    Each VAD region is transcribed independently. Whisper timestamps are shifted
    back to the original audio time axis before matching them with pyannote.
    """
    if getattr(args, "skip_asr", False):
        return "", [], []
    if args.disable_vad or vad_model is None:
        result = _whisper_call(
            asr_pipe,
            str(audio),
            args,
            allow_chunking=True,
        )
        return (
            str(result.get("text", "")).strip(),
            _extract_words(result),
            [],
        )

    waveform, regions = detect_vad_regions(
        audio,
        vad_model,
        args,
    )

    print(
        f"Silero VAD detected {len(regions)} speech regions.",
        flush=True,
    )

    if not regions:
        return "", [], []

    all_words: list[dict[str, Any]] = []
    texts: list[str] = []

    # Similar-length regions share a batch; offsets remain attached to each input.
    ordered = sorted(regions, key=lambda r: r["end_sample"] - r["start_sample"])
    timed_texts = []
    for first in range(0, len(ordered), args.asr_batch_size):
        batch = ordered[first:first + args.asr_batch_size]
        inputs = [
            {"raw": waveform[r["start_sample"]:r["end_sample"]].cpu().numpy().astype(np.float32),
             "sampling_rate": 16000}
            for r in batch
        ]
        print(f"  ASR regions: {min(first + len(batch), len(ordered))}/{len(ordered)}", flush=True)
        results = _whisper_call(asr_pipe, inputs, args, allow_chunking=False)
        if len(results) != len(batch):
            raise RuntimeError("ASR batch returned an unexpected number of results")
        for region, result in zip(batch, results):
            text = str(result.get("text", "")).strip()
            if text:
                timed_texts.append((region["start"], text))
            all_words.extend(_extract_words(result, offset_s=region["start"]))
    texts = [text for _, text in sorted(timed_texts)]

    all_words.sort(key=lambda word: (word["start"], word["end"]))

    clean_regions = [
        {
            "start": float(region["start"]),
            "end": float(region["end"]),
            "duration": float(region["end"] - region["start"]),
        }
        for region in regions
    ]

    return " ".join(texts).strip(), all_words, clean_regions

def assign_words_to_diarization(
    rows: list[dict[str, Any]],
    words: list[dict[str, Any]],
) -> None:
    """
    Map each ASR word to every diarization segment containing the word midpoint.
    Overlap segments are intentionally allowed to receive the same word, but they
    are excluded from context-based speaker correction later.
    """
    buckets: list[list[str]] = [[] for _ in rows]

    word_idx = 0
    for i, row in enumerate(rows):
        start = row["start"]
        end = row["end"]

        while word_idx < len(words) and words[word_idx]["end"] < start:
            word_idx += 1

        j = word_idx
        while j < len(words) and words[j]["start"] <= end:
            word = words[j]
            midpoint = 0.5 * (word["start"] + word["end"])
            if start <= midpoint <= end:
                buckets[i].append(word["text"])
            j += 1

    for row, pieces in zip(rows, buckets):
        # Word-level Whisper chunks are already token/word-like. Spaces are
        # adequate for semantic encoding even if punctuation spacing is imperfect.
        row["transcript"] = " ".join(piece.strip() for piece in pieces).strip()


# ---------------------------------------------------------------------
# Acoustic speaker embeddings and speaker prototypes
# ---------------------------------------------------------------------

def load_speaker_embedding_inference(
    args: argparse.Namespace,
    device: torch.device,
) -> Inference:
    print(
        f"Loading speaker embedding model: {args.speaker_embedding_model}",
        flush=True,
    )

    # The model is public today, but token support is kept for gated-cache setups.
    try:
        model = Model.from_pretrained(
            args.speaker_embedding_model,
            token=args.hf_token,
        )
    except TypeError:
        model = Model.from_pretrained(
            args.speaker_embedding_model,
            use_auth_token=args.hf_token,
        )

    if model is None:
        raise RuntimeError(
            f"Could not load speaker embedding model: "
            f"{args.speaker_embedding_model}"
        )

    inference = Inference(model, window="whole")
    inference.to(device)
    return inference


def extract_segment_speaker_embeddings(
    rows: list[dict[str, Any]],
    audio: Path,
    inference: Inference,
) -> None:
    # Decode once; crop from memory rather than opening the file for every turn.
    waveform, sample_rate = inference.model.audio(str(audio))
    audio_in_memory = {"waveform": waveform, "sample_rate": sample_rate}
    for index, row in enumerate(rows, start=1):
        excerpt = Segment(row["start"], row["end"])
        try:
            embedding = inference.crop(audio_in_memory, excerpt)
            embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if np.all(np.isfinite(embedding)) and np.linalg.norm(embedding) > 0:
                row["audio_embedding"] = unit_vector(embedding)
        except Exception as error:
            print(
                f"WARNING: speaker embedding failed for "
                f"{row['start']:.3f}-{row['end']:.3f}s: {error}",
                flush=True,
            )

        if index % 100 == 0:
            print(
                f"  speaker embeddings: {index}/{len(rows)}",
                flush=True,
            )


def build_acoustic_centroids(
    rows: list[dict[str, Any]],
    speakers: list[str],
    seed_min_duration: float,
) -> dict[str, np.ndarray]:
    centroids = AcousticCentroids()

    for speaker in speakers:
        speaker_rows = [
            row
            for row in rows
            if row["baseline_speaker"] == speaker
            and row["audio_embedding"] is not None
            and not row["overlap"]
        ]

        preferred = [
            row
            for row in speaker_rows
            if row["duration"] >= seed_min_duration
        ]
        selected = preferred if preferred else speaker_rows

        if not selected:
            continue

        vectors = np.stack([row["audio_embedding"] for row in selected])
        # Cap duration weight so one very long turn does not dominate.
        weights = np.asarray(
            [min(max(row["duration"], 0.1), 5.0) for row in selected],
            dtype=np.float32,
        )
        centroid = np.average(vectors, axis=0, weights=weights)
        centroids[speaker] = unit_vector(centroid)
        centroids.sums[speaker] = (vectors * weights[:, None]).sum(axis=0)
        centroids.weights[speaker] = float(weights.sum())
        for row, weight in zip(selected, weights):
            row["centroid_weight"] = float(weight)

    return centroids


def compute_audio_scores(
    row: dict[str, Any],
    speakers: list[str],
    centroids: dict[str, np.ndarray],
) -> dict[str, float]:
    embedding = row["audio_embedding"]
    baseline = row["baseline_speaker"]

    if embedding is None:
        row["independent_profile"] = False
        # Conservative fallback: no acoustic evidence -> never let context
        # freely replace the baseline diarization decision.
        return {
            speaker: 1.0 if speaker == baseline else 0.0
            for speaker in speakers
        }

    scores = {}
    row["independent_profile"] = True
    for speaker in speakers:
        centroid = centroids.get(speaker)
        weight = row.get("centroid_weight", 0.0) if speaker == baseline else 0.0
        if isinstance(centroids, AcousticCentroids) and weight:
            remaining = centroids.weights[speaker] - weight
            vector = centroids.sums[speaker] - weight * embedding
            if remaining <= 1e-6 or np.linalg.norm(vector) <= 1e-6:
                row["independent_profile"] = False
                centroid = None
            else:
                centroid = unit_vector(vector)
        if speaker == baseline and centroid is None:
            row["independent_profile"] = False
        scores[speaker] = cosine01(embedding, centroid)

    # If a centroid could not be built, treat it neutrally rather than as strong
    # evidence either way.
    return scores


# ---------------------------------------------------------------------
# Semantic encoder
# ---------------------------------------------------------------------

def resolve_semantic_device(
    name: str,
    main_device: torch.device,
) -> str:
    if name == "cpu":
        return "cpu"
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for semantic model.")
        return "cuda"
    # auto
    return "cuda" if main_device.type == "cuda" else "cpu"


def load_semantic_model(args: argparse.Namespace, device: str):
    if args.disable_semantic_memory:
        return None

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for semantic memory. "
            "Install it with: pip install -U sentence-transformers"
        ) from exc

    print(
        f"Loading semantic model: {args.semantic_model} on {device}",
        flush=True,
    )
    return SentenceTransformer(args.semantic_model, device=device)


def encode_segment_texts(
    rows: list[dict[str, Any]],
    semantic_model: Any,
    args: argparse.Namespace,
) -> None:
    if semantic_model is None:
        return

    valid_indices = [
        i
        for i, row in enumerate(rows)
        if len(row["transcript"].strip()) >= args.semantic_min_chars
        and not row["overlap"]
    ]

    if not valid_indices:
        return

    texts = [rows[i]["transcript"] for i in valid_indices]

    embeddings = semantic_model.encode(
        texts,
        batch_size=args.semantic_batch_size,
        normalize_embeddings=True,
        show_progress_bar=not args.no_progress,
        convert_to_numpy=True,
    )

    for index, embedding in zip(valid_indices, embeddings):
        rows[index]["semantic_embedding"] = np.asarray(
            embedding,
            dtype=np.float32,
        ).reshape(-1)


# ---------------------------------------------------------------------
# Context-aware reranking
# ---------------------------------------------------------------------

def update_semantic_memory(
    memory: SpeakerMemory,
    embedding: np.ndarray,
    utterance: str,
    args: argparse.Namespace,
) -> None:
    embedding = unit_vector(embedding)

    if memory.semantic_centroid is None:
        memory.semantic_centroid = embedding
    else:
        memory.semantic_centroid = unit_vector(
            args.semantic_ema * memory.semantic_centroid
            + (1.0 - args.semantic_ema) * embedding
        )

    memory.semantic_count += 1
    memory.recent_utterances.append(utterance)
    if len(memory.recent_utterances) > args.history_size:
        del memory.recent_utterances[:-args.history_size]


def recency_score(
    start: float,
    memory: SpeakerMemory,
    tau: float,
) -> float:
    if memory.last_end is None:
        return 0.5

    gap = max(0.0, start - memory.last_end)
    # Neutral=0.5 for old turns; approaches 1.0 for very recent turns.
    return 0.5 + 0.5 * math.exp(-gap / tau)


def rerank_segments(
    rows: list[dict[str, Any]],
    speakers: list[str],
    centroids: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, SpeakerMemory]:
    memories = {speaker: SpeakerMemory() for speaker in speakers}

    effective_semantic_weight = (
        0.0 if args.disable_semantic_memory else args.semantic_weight
    )
    effective_temporal_weight = (
        0.0 if args.disable_temporal_prior else args.temporal_weight
    )

    total_weight = (
        args.audio_weight
        + effective_semantic_weight
        + effective_temporal_weight
        + args.baseline_weight
    )

    for row in rows:
        baseline = row["baseline_speaker"]

        audio_scores = compute_audio_scores(row, speakers, centroids)
        row["audio_scores"] = json_scores(audio_scores)

        other_audio_scores = [
            score
            for speaker, score in audio_scores.items()
            if speaker != baseline
        ]
        best_other_audio = (
            max(other_audio_scores) if other_audio_scores else 0.0
        )
        base_audio_margin = audio_scores[baseline] - best_other_audio
        row["acoustic_margin"] = float(base_audio_margin)

        # Do not apply semantic corrections inside regions of overlapping speech.
        ambiguous = (
            row["audio_embedding"] is not None
            and not row["overlap"]
            and row.get("independent_profile", False)
            and base_audio_margin < args.ambiguity_margin
        )
        row["ambiguous"] = bool(ambiguous)

        ranked_audio = sorted(
            speakers,
            key=lambda speaker: audio_scores[speaker],
            reverse=True,
        )
        candidates = ranked_audio[: args.candidate_top_k]
        if baseline not in candidates:
            candidates.append(baseline)

        semantic_scores: dict[str, float] = {}
        temporal_scores: dict[str, float] = {}
        fused_scores: dict[str, float] = {}

        for speaker in candidates:
            memory = memories[speaker]

            if (
                row["semantic_embedding"] is not None
                and memory.semantic_centroid is not None
            ):
                semantic_score = cosine01(
                    row["semantic_embedding"],
                    memory.semantic_centroid,
                )
            else:
                # 0.5 = neutral/no evidence.
                semantic_score = 0.5

            temporal_score = recency_score(
                row["start"],
                memory,
                args.temporal_tau,
            )
            baseline_prior = 1.0 if speaker == baseline else 0.0

            fused = (
                args.audio_weight * audio_scores[speaker]
                + effective_semantic_weight * semantic_score
                + effective_temporal_weight * temporal_score
                + args.baseline_weight * baseline_prior
            ) / total_weight

            semantic_scores[speaker] = semantic_score
            temporal_scores[speaker] = temporal_score
            fused_scores[speaker] = fused

        row["semantic_scores"] = json_scores(semantic_scores)
        row["temporal_scores"] = json_scores(temporal_scores)
        row["fusion_scores"] = json_scores(fused_scores)

        ranked_fused = sorted(
            candidates,
            key=lambda speaker: fused_scores[speaker],
            reverse=True,
        )
        proposed = ranked_fused[0]

        runner_up = (
            fused_scores[ranked_fused[1]]
            if len(ranked_fused) > 1
            else 0.0
        )
        proposal_margin = fused_scores[proposed] - runner_up
        row["proposal_margin"] = float(proposal_margin)

        final_speaker = baseline
        changed = False
        change_reason = "baseline_kept"

        if ambiguous and proposed != baseline:
            gain_over_baseline = (
                fused_scores[proposed] - fused_scores[baseline]
            )
            audio_drop = (
                audio_scores[baseline] - audio_scores[proposed]
            )

            if gain_over_baseline < args.rerank_min_gain:
                change_reason = "insufficient_fusion_gain"
            elif audio_drop > args.max_audio_drop:
                change_reason = "context_blocked_by_audio_guard"
            else:
                final_speaker = proposed
                changed = True
                change_reason = "context_rerank"

        elif row["overlap"]:
            change_reason = "overlap_protected"
        elif not ambiguous:
            change_reason = "high_acoustic_confidence"

        row["final_speaker"] = final_speaker
        row["changed"] = changed
        row["change_reason"] = change_reason

        final_other_scores = [
            score
            for speaker, score in fused_scores.items()
            if speaker != final_speaker
        ]
        final_decision_margin = fused_scores[final_speaker] - (
            max(final_other_scores) if final_other_scores else 0.0
        )
        row["fusion_margin"] = float(final_decision_margin)

        # Causal speaker recency memory always follows the final label.
        final_memory = memories[final_speaker]
        final_memory.last_end = max(
            row["end"],
            final_memory.last_end or row["end"],
        )

        # Semantic memory is updated only with sufficiently trustworthy turns.
        can_update_semantic = (
            not args.disable_semantic_memory
            and row["semantic_embedding"] is not None
            and not row["overlap"]
            and row["duration"] >= args.memory_min_duration
            and len(row["transcript"].strip()) >= args.semantic_min_chars
        )

        can_update_semantic = (can_update_semantic
                               and final_decision_margin >= args.memory_update_margin)

        row["memory_updated"] = bool(can_update_semantic)

        if can_update_semantic:
            update_semantic_memory(
                final_memory,
                row["semantic_embedding"],
                row["transcript"],
                args,
            )

    return memories


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

def annotation_from_final_rows(
    rows: list[dict[str, Any]],
    uri: str,
) -> Annotation:
    annotation = Annotation(uri=uri)

    for row in rows:
        segment = Segment(row["start"], row["end"])
        annotation[segment, row["track"]] = row["final_speaker"]

    return annotation


def write_annotation_csv(
    annotation: Annotation,
    path: Path,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("start", "end", "duration", "speaker", "track"),
        )
        writer.writeheader()

        for segment, track, speaker in annotation.itertracks(
            yield_label=True
        ):
            writer.writerow(
                {
                    "start": round(float(segment.start), 6),
                    "end": round(float(segment.end), 6),
                    "duration": round(float(segment.end - segment.start), 6),
                    "speaker": str(speaker),
                    "track": str(track),
                }
            )


def diagnostic_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "start": round(row["start"], 6),
        "end": round(row["end"], 6),
        "duration": round(row["duration"], 6),
        "track": row["track"],
        "baseline_speaker": row["baseline_speaker"],
        "final_speaker": row["final_speaker"],
        "changed": row["changed"],
        "change_reason": row["change_reason"],
        "overlap": row["overlap"],
        "ambiguous": row["ambiguous"],
        "independent_profile": row.get("independent_profile"),
        "acoustic_margin": round(row["acoustic_margin"], 6),
        "fusion_margin": round(row["fusion_margin"], 6),
        "memory_updated": row["memory_updated"],
        "transcript": row["transcript"],
        "audio_scores": row["audio_scores"],
        "semantic_scores": row["semantic_scores"],
        "temporal_scores": row["temporal_scores"],
        "fusion_scores": row["fusion_scores"],
    }


def write_outputs(
    base_annotation: Annotation,
    final_annotation: Annotation,
    rows: list[dict[str, Any]],
    full_asr_text: str,
    asr_words: list[dict[str, Any]],
    vad_regions: list[dict[str, float]],
    memories: dict[str, SpeakerMemory],
    audio: Path,
    prefix: Path,
    args: argparse.Namespace,
) -> None:
    final_rttm = path_with_tag(prefix, "", ".rttm")
    final_csv = path_with_tag(prefix, "", ".csv")
    final_json = path_with_tag(prefix, "", ".json")

    base_rttm = path_with_tag(prefix, "_base", ".rttm")
    base_csv = path_with_tag(prefix, "_base", ".csv")
    diagnostic_csv = path_with_tag(prefix, "_memory", ".csv")
    asr_json = path_with_tag(prefix, "_asr", ".json")

    output_paths = [
        final_rttm,
        final_csv,
        final_json,
        base_rttm,
        base_csv,
        diagnostic_csv,
        asr_json,
        path_with_tag(prefix, "_speaker_embeddings", ".npz"),
    ]

    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output exists; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    with final_rttm.open("w", encoding="utf-8") as stream:
        final_annotation.write_rttm(stream)

    with base_rttm.open("w", encoding="utf-8") as stream:
        base_annotation.write_rttm(stream)

    write_annotation_csv(final_annotation, final_csv)
    write_annotation_csv(base_annotation, base_csv)

    diagnostics = [diagnostic_row(row) for row in rows]

    with diagnostic_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        fieldnames = list(diagnostics[0].keys()) if diagnostics else [
            "start",
            "end",
            "duration",
            "track",
            "baseline_speaker",
            "final_speaker",
            "changed",
            "change_reason",
            "overlap",
            "ambiguous",
            "acoustic_margin",
            "fusion_margin",
            "memory_updated",
            "transcript",
            "audio_scores",
            "semantic_scores",
            "temporal_scores",
            "fusion_scores",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for item in diagnostics:
            csv_item = dict(item)
            for key in (
                "audio_scores",
                "semantic_scores",
                "temporal_scores",
                "fusion_scores",
            ):
                csv_item[key] = json.dumps(
                    csv_item[key],
                    ensure_ascii=False,
                    sort_keys=True,
                )
            writer.writerow(csv_item)

    changed_count = sum(bool(row["changed"]) for row in rows)
    ambiguous_count = sum(bool(row["ambiguous"]) for row in rows)
    overlap_count = sum(bool(row["overlap"]) for row in rows)

    payload = {
        "audio": str(audio),
        "uri": audio.stem,
        "checkpoint": str(args.checkpoint.resolve()),
        "base_pipeline": args.base_pipeline,
        "asr_model": args.asr_model,
        "semantic_model": (
            None if args.disable_semantic_memory else args.semantic_model
        ),
        "speaker_embedding_model": args.speaker_embedding_model,
        "num_detected_speakers": len(base_annotation.labels()),
        "speakers": [str(label) for label in base_annotation.labels()],
        "summary": {
            "num_segments": len(rows),
            "ambiguous_segments": ambiguous_count,
            "changed_segments": changed_count,
            "overlap_protected_segments": overlap_count,
            "change_rate": (
                changed_count / len(rows) if rows else 0.0
            ),
        },
        "fusion_config": {
            "ambiguity_margin": args.ambiguity_margin,
            "audio_weight": args.audio_weight,
            "semantic_weight": (
                0.0
                if args.disable_semantic_memory
                else args.semantic_weight
            ),
            "temporal_weight": (
                0.0
                if args.disable_temporal_prior
                else args.temporal_weight
            ),
            "baseline_weight": args.baseline_weight,
            "rerank_min_gain": args.rerank_min_gain,
            "max_audio_drop": args.max_audio_drop,
            "memory_update_margin": args.memory_update_margin,
            "semantic_ema": args.semantic_ema,
        },
        "transcript": full_asr_text,
        "segments": diagnostics,
        "final_memory": {
            speaker: {
                "semantic_count": memory.semantic_count,
                "last_end": memory.last_end,
                "recent_utterances": memory.recent_utterances,
            }
            for speaker, memory in memories.items()
        },
    }

    final_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    asr_json.write_text(
        json.dumps(
            {
                "audio": str(audio),
                "model": args.asr_model,
                "language": args.asr_language or None,
                "asr_enabled": not args.skip_asr,
                "num_beams": args.asr_num_beams,
                "max_new_tokens": args.asr_max_new_tokens,
                "vad_enabled": not args.skip_asr and not args.disable_vad,
                "vad_config": {
                    "threshold": args.vad_threshold,
                    "min_speech_ms": args.vad_min_speech_ms,
                    "min_silence_ms": args.vad_min_silence_ms,
                    "speech_pad_ms": args.vad_speech_pad_ms,
                    "max_speech_s": args.vad_max_speech_s,
                },
                "vad_regions": vad_regions,
                "text": full_asr_text,
                "words": asr_words,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_speaker_embedding_sidecar(path_with_tag(prefix, "_speaker_embeddings", ".npz"),
                                    rows, audio.stem, args.speaker_embedding_model)

    print(f"FINAL RTTM:       {final_rttm}", flush=True)
    print(f"FINAL CSV:        {final_csv}", flush=True)
    print(f"FINAL JSON:       {final_json}", flush=True)
    print(f"BASE RTTM:        {base_rttm}", flush=True)
    print(f"DIAGNOSTIC CSV:   {diagnostic_csv}", flush=True)
    print(f"ASR JSON:         {asr_json}", flush=True)
    print(
        f"Reranking: {changed_count}/{len(rows)} segments changed; "
        f"{ambiguous_count} acoustically ambiguous.",
        flush=True,
    )


# ---------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------


class AcousticCentroids(dict):
    def __init__(self):
        super().__init__()
        self.sums = {}
        self.weights = {}


class LazyModel:
    """Load only when an uncached stage actually needs this model."""
    def __init__(self, factory):
        self.factory = factory
        self.instance = None

    def get(self):
        if self.instance is None:
            self.instance = self.factory()
        return self.instance

    def __getattr__(self, name):
        return getattr(self.get(), name)

    def __call__(self, *args, **kwargs):
        return self.get()(*args, **kwargs)

    def release(self):
        self.instance = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_cache_path(audio, args, stage="features"):
    if args.cache_dir is None:
        return None
    # Device/batching are included because they can affect numerical outputs.
    keys = ["base_pipeline", "num_speakers", "min_speakers", "max_speakers",
            "asr_model", "asr_language", "asr_chunk_length_s", "asr_batch_size",
            "disable_vad", "vad_threshold", "vad_min_speech_ms",
            "vad_min_silence_ms", "vad_speech_pad_ms", "vad_max_speech_s",
            "speaker_embedding_model", "semantic_model", "semantic_min_chars",
            "disable_semantic_memory", "semantic_batch_size", "device",
            "asr_device", "semantic_device", "segmentation_batch_size",
            "embedding_batch_size"]
    if stage == "baseline":
        keys = ["base_pipeline", "num_speakers", "min_speakers", "max_speakers",
                "device", "segmentation_batch_size", "embedding_batch_size"]
    else:
        keys += ["asr_num_beams", "asr_max_new_tokens", "skip_asr"]
    config = {key: getattr(args, key) for key in keys}
    if not hasattr(args, "_checkpoint_digest"):
        args._checkpoint_digest = file_digest(args.checkpoint)
    versions = {}
    for package in ("torch", "pyannote.audio", "transformers", "silero-vad", "sentence-transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    config.update(version=3, stage=stage, audio=file_digest(audio),
                  checkpoint=args._checkpoint_digest, packages=versions)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    return args.cache_dir / (key + ".npz")


def save_features(path, rows, text, words, regions):
    if path is None:
        return
    arrays = {}
    serial_rows = []
    for i, row in enumerate(rows):
        item = dict(row)
        for field in ("audio_embedding", "semantic_embedding"):
            value = item.pop(field)
            item[field] = value is not None
            if value is not None:
                arrays[f"{field}_{i}"] = value
        serial_rows.append(item)
    payload = dict(rows=serial_rows, text=text, words=words, regions=regions)
    arrays["metadata"] = np.asarray(json.dumps(payload, ensure_ascii=False))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load_features(path):
    with np.load(path, allow_pickle=False) as archive:
        payload = json.loads(str(archive["metadata"].item()))
        for i, row in enumerate(payload["rows"]):
            for field in ("audio_embedding", "semantic_embedding"):
                row[field] = archive[f"{field}_{i}"].copy() if row[field] else None
    return payload


def process_one(
    diarization_pipeline: Pipeline,
    speaker_embedding_inference: Inference,
    asr_pipe: Any,
    vad_model: Any,
    semantic_model: Any,
    audio: Path,
    prefix: Path,
    args: argparse.Namespace,
    kwargs: dict[str, int],
) -> None:
    print(f"\nProcessing {audio}", flush=True)

    started = time.perf_counter()
    cache_path = feature_cache_path(audio, args)
    cache_hit = cache_path is not None and cache_path.exists() and not args.refresh_cache
    if cache_hit:
        print(f"Using cached features: {cache_path}", flush=True)
        cached = load_features(cache_path)
        rows = cached["rows"]
        full_asr_text, asr_words, vad_regions = cached["text"], cached["words"], cached["regions"]
        base_annotation = annotation_from_final_rows(rows, audio.stem)
    else:
        baseline_path = feature_cache_path(audio, args, stage="baseline")
        if baseline_path is not None and baseline_path.exists() and not args.refresh_cache:
            rows = load_features(baseline_path)["rows"]
            base_annotation = annotation_from_final_rows(rows, audio.stem)
            print("Using cached pyannote baseline", flush=True)
        else:
            base_annotation = run_diarization(diarization_pipeline, audio, args, kwargs)
            rows = rows_from_annotation(base_annotation)
            save_features(baseline_path, rows, "", [], [])
        if not rows:
            raise RuntimeError("Pyannote returned no diarization segments")
        if isinstance(diarization_pipeline, LazyModel):
            diarization_pipeline.release()
        stage = time.perf_counter()
        print(f"Pyannote: {stage - started:.2f}s", flush=True)
        asr_path = cache_path.with_suffix(".asr.npz") if cache_path is not None else None
        if args.skip_asr:
            print("Skipping Silero VAD and Whisper", flush=True)
            full_asr_text, asr_words, vad_regions = "", [], []
        elif asr_path is not None and asr_path.exists() and not args.refresh_cache:
            cached_asr = load_features(asr_path)
            rows = cached_asr["rows"]
            full_asr_text, asr_words, vad_regions = cached_asr["text"], cached_asr["words"], cached_asr["regions"]
            print("Using cached ASR", flush=True)
        else:
            full_asr_text, asr_words, vad_regions = transcribe_audio(
                asr_pipe, audio, args, vad_model=vad_model.get() if isinstance(vad_model, LazyModel) else vad_model)
            assign_words_to_diarization(rows, asr_words)
            save_features(asr_path, rows, full_asr_text, asr_words, vad_regions)
        if isinstance(asr_pipe, LazyModel):
            asr_pipe.release()
        print(f"ASR/VAD: {time.perf_counter() - stage:.2f}s", flush=True)
        stage = time.perf_counter()
        extract_segment_speaker_embeddings(rows, audio, speaker_embedding_inference)
        if isinstance(speaker_embedding_inference, LazyModel):
            speaker_embedding_inference.release()
        print(f"Voice embeddings: {time.perf_counter() - stage:.2f}s", flush=True)
        stage = time.perf_counter()
        if semantic_model is not None:
            encode_segment_texts(rows, semantic_model, args)
            if isinstance(semantic_model, LazyModel):
                semantic_model.release()
        print(f"Text embeddings: {time.perf_counter() - stage:.2f}s", flush=True)
        save_features(cache_path, rows, full_asr_text, asr_words, vad_regions)

    speakers = [str(label) for label in base_annotation.labels()]
    centroids = build_acoustic_centroids(rows, speakers, args.seed_min_duration)
    print(f"Features ready: {time.perf_counter() - started:.2f}s; cache_hit={cache_hit}", flush=True)

    # 5) Causal memory-aware reranking, only on acoustically ambiguous turns.
    print("Running context-aware speaker reranking...", flush=True)
    memories = rerank_segments(
        rows,
        speakers,
        centroids,
        args,
    )

    # 6) Build corrected annotation and save both baseline and corrected outputs.
    final_annotation = annotation_from_final_rows(
        rows,
        uri=audio.stem,
    )

    for row in rows:
        marker = "*" if row["changed"] else " "
        print(
            f"{marker} {row['start']:9.3f} {row['end']:9.3f} "
            f"{row['baseline_speaker']} -> {row['final_speaker']} | "
            f"{row['transcript']}",
            flush=True,
        )

    write_outputs(
        base_annotation=base_annotation,
        final_annotation=final_annotation,
        rows=rows,
        full_asr_text=full_asr_text,
        asr_words=asr_words,
        vad_regions=vad_regions,
        memories=memories,
        audio=audio,
        prefix=prefix,
        args=args,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    validate_args(args)

    main_device = resolve_device(args.device)
    asr_device = resolve_child_device(args.asr_device, main_device)
    semantic_device = resolve_semantic_device(
        args.semantic_device,
        main_device,
    )

    print(f"Pyannote device: {main_device}", flush=True)
    print(f"ASR device:      {asr_device}", flush=True)
    print(f"Semantic device: {semantic_device}", flush=True)

    audio_files, input_root = collect_audio(args)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    diarization_pipeline = LazyModel(lambda: load_finetuned_pipeline(args, main_device))
    speaker_embedding_inference = LazyModel(lambda: load_speaker_embedding_inference(args, main_device))
    asr_pipe = None if args.skip_asr else LazyModel(lambda: load_asr_pipeline(args, asr_device))
    vad_model = None if args.skip_asr or args.disable_vad else LazyModel(lambda: load_vad_model(args))
    semantic_model = None if args.disable_semantic_memory else LazyModel(
        lambda: load_semantic_model(args, semantic_device))

    kwargs = speaker_kwargs(args)
    print(
        f"Speaker constraints: {kwargs or 'automatic'}",
        flush=True,
    )

    failures: list[dict[str, str]] = []

    for index, audio in enumerate(audio_files, start=1):
        print(
            f"\n========== {index}/{len(audio_files)} ==========",
            flush=True,
        )
        prefix = destination_prefix(
            audio,
            output_dir,
            input_root,
        )

        try:
            process_one(
                diarization_pipeline=diarization_pipeline,
                speaker_embedding_inference=speaker_embedding_inference,
                asr_pipe=asr_pipe,
                vad_model=vad_model,
                semantic_model=semantic_model,
                audio=audio,
                prefix=prefix,
                args=args,
                kwargs=kwargs,
            )
        except Exception as error:
            if not args.continue_on_error:
                raise

            traceback.print_exc()
            failures.append(
                {
                    "audio": str(audio),
                    "error": f"{type(error).__name__}: {error}",
                }
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if failures:
        failure_path = output_dir / "inference_failures.json"
        failure_path.write_text(
            json.dumps(
                failures,
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Completed with {len(failures)} failures: "
            f"{failure_path}",
            flush=True,
        )
        sys.exit(1)

    print("\nInference completed successfully.", flush=True)


if __name__ == "__main__":
    main()
