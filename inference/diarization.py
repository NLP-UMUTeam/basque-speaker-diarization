#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from pyannote.audio import Inference, Model, Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook


AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aac",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a pyannote speaker diarization pipeline, optionally "
            "replacing its segmentation model with a fine-tuned checkpoint."
        )
    )

    # ---------------------------------------------------------
    # Pipeline / checkpoint
    # ---------------------------------------------------------

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional fine-tuned segmentation checkpoint. "
            "If omitted, the original segmentation model from "
            "--base-pipeline is used."
        ),
    )

    parser.add_argument(
        "--base-pipeline",
        default="pyannote/speaker-diarization-3.1",
        help="Base pyannote diarization pipeline.",
    )

    # ---------------------------------------------------------
    # Input
    # ---------------------------------------------------------

    inputs = parser.add_mutually_exclusive_group(required=True)

    inputs.add_argument(
        "--audio",
        type=Path,
        help="Single audio file.",
    )

    inputs.add_argument(
        "--audio-dir",
        type=Path,
        help="Directory containing audio files.",
    )

    # ---------------------------------------------------------
    # Output
    # ---------------------------------------------------------

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively inside --audio-dir.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )

    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing other files when one fails.",
    )

    # ---------------------------------------------------------
    # Runtime
    # ---------------------------------------------------------

    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face token. Defaults to environment variable HF_TOKEN.",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--segmentation-batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
    )

    # ---------------------------------------------------------
    # Speaker constraints
    # ---------------------------------------------------------

    speakers = parser.add_argument_group("speaker constraints")

    speakers.add_argument(
        "--num-speakers",
        type=int,
    )

    speakers.add_argument(
        "--min-speakers",
        type=int,
    )

    speakers.add_argument(
        "--max-speakers",
        type=int,
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:

    # Checkpoint is OPTIONAL
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)

    if args.audio is not None and not args.audio.is_file():
        raise FileNotFoundError(args.audio)

    if args.audio_dir is not None and not args.audio_dir.is_dir():
        raise NotADirectoryError(args.audio_dir)

    if not args.hf_token:
        raise RuntimeError(
            "Export HF_TOKEN or pass --hf-token."
        )

    if args.segmentation_batch_size < 1:
        raise ValueError(
            "--segmentation-batch-size must be >= 1."
        )

    if args.embedding_batch_size < 1:
        raise ValueError(
            "--embedding-batch-size must be >= 1."
        )

    values = (
        args.num_speakers,
        args.min_speakers,
        args.max_speakers,
    )

    if any(
        value is not None and value < 1
        for value in values
    ):
        raise ValueError(
            "Speaker counts must be >= 1."
        )

    if args.num_speakers is not None and (
        args.min_speakers is not None
        or args.max_speakers is not None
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
        raise ValueError(
            "--min-speakers cannot exceed --max-speakers."
        )


def check_pyannote_version() -> str:
    try:
        installed = version("pyannote.audio")
    except PackageNotFoundError:
        installed = "unknown"

    if installed != "unknown":
        try:
            major = int(installed.split(".", 1)[0])
        except ValueError:
            major = 3

        if major >= 4:
            raise RuntimeError(
                "This script targets pyannote.audio 3.x. "
                "Install pyannote.audio==3.4.0."
            )

    return installed


def resolve_device(name: str) -> torch.device:

    if name == "cpu":
        return torch.device("cpu")

    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return torch.device("cuda")

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def collect_audio(
    args: argparse.Namespace,
) -> tuple[list[Path], Path | None]:

    if args.audio is not None:
        return [args.audio.resolve()], None

    root = args.audio_dir.resolve()

    iterator = (
        root.rglob("*")
        if args.recursive
        else root.glob("*")
    )

    files = sorted(
        path.resolve()
        for path in iterator
        if (
            path.is_file()
            and path.suffix.lower() in AUDIO_EXTENSIONS
        )
    )

    if not files:
        raise RuntimeError(
            f"No supported audio files found in {root}."
        )

    return files, root


def load_pipeline(
    args: argparse.Namespace,
    device: torch.device,
) -> Pipeline:

    # =========================================================
    # Load base pipeline
    # =========================================================

    print(
        f"Loading base pipeline: {args.base_pipeline}",
        flush=True,
    )

    pipeline = Pipeline.from_pretrained(
        args.base_pipeline,
        token=args.hf_token,
    )

    if pipeline is None:
        raise RuntimeError(
            f"Could not load {args.base_pipeline}."
        )

    if not hasattr(pipeline, "_segmentation"):
        raise RuntimeError(
            "Expected a compatible pyannote "
            "speaker diarization pipeline."
        )

    # =========================================================
    # OPTIONAL segmentation checkpoint
    # =========================================================

    if args.checkpoint is not None:

        print(
            f"Loading fine-tuned segmentation checkpoint: "
            f"{args.checkpoint}",
            flush=True,
        )

        original_powerset = bool(
            pipeline._segmentation
            .model
            .specifications
            .powerset
        )

        model = Model.from_pretrained(
            str(args.checkpoint.resolve())
        )

        if model is None:
            raise RuntimeError(
                f"Could not load checkpoint "
                f"{args.checkpoint}."
            )

        checkpoint_powerset = bool(
            model.specifications.powerset
        )

        if checkpoint_powerset != original_powerset:
            raise RuntimeError(
                "The fine-tuned segmentation model is "
                "incompatible with the base pipeline: "
                f"base powerset={original_powerset}, "
                f"checkpoint powerset={checkpoint_powerset}."
            )

        duration = float(
            model.specifications.duration
        )

        step_ratio = float(
            pipeline.segmentation_step
        )

        # -----------------------------------------------------
        # Replace ONLY the segmentation model.
        #
        # Embedding model, clustering and pipeline
        # hyperparameters remain those from the base pipeline.
        # -----------------------------------------------------

        pipeline.segmentation_model = model

        pipeline._segmentation = Inference(
            model,
            duration=duration,
            step=step_ratio * duration,
            skip_aggregation=True,
            batch_size=args.segmentation_batch_size,
        )

        print(
            "Segmentation source: FINE-TUNED checkpoint",
            flush=True,
        )

        print(
            f"Segmentation duration: {duration:.3f}s",
            flush=True,
        )

        print(
            f"Segmentation step: "
            f"{step_ratio * duration:.3f}s "
            f"(ratio={step_ratio:.3f})",
            flush=True,
        )

    else:

        # =====================================================
        # No checkpoint -> pure baseline pipeline
        # =====================================================

        print(
            "No --checkpoint provided.",
            flush=True,
        )

        print(
            "Segmentation source: BASE PIPELINE",
            flush=True,
        )

        # Change inference batch size without changing model
        try:
            pipeline._segmentation.batch_size = (
                args.segmentation_batch_size
            )
        except Exception as error:
            print(
                "Warning: could not modify segmentation "
                f"batch size: {error}",
                flush=True,
            )

    # =========================================================
    # Embedding batch size
    # =========================================================

    pipeline.embedding_batch_size = (
        args.embedding_batch_size
    )

    # =========================================================
    # Move pipeline to device
    # =========================================================

    pipeline.to(device)

    print(
        f"Pipeline ready on {device}",
        flush=True,
    )

    print(
        f"Segmentation batch size: "
        f"{args.segmentation_batch_size}",
        flush=True,
    )

    print(
        f"Embedding batch size: "
        f"{args.embedding_batch_size}",
        flush=True,
    )

    return pipeline


def speaker_kwargs(
    args: argparse.Namespace,
) -> dict[str, int]:

    if args.num_speakers is not None:
        return {
            "num_speakers": args.num_speakers
        }

    kwargs: dict[str, int] = {}

    if args.min_speakers is not None:
        kwargs["min_speakers"] = (
            args.min_speakers
        )

    if args.max_speakers is not None:
        kwargs["max_speakers"] = (
            args.max_speakers
        )

    return kwargs


def destination_prefix(
    audio: Path,
    output_dir: Path,
    input_root: Path | None,
) -> Path:

    relative_parent = (
        Path()
        if input_root is None
        else audio.parent.relative_to(input_root)
    )

    directory = (
        output_dir
        / relative_parent
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return directory / audio.stem


def rows_from_annotation(
    annotation: Any,
) -> list[dict[str, Any]]:

    rows: list[dict[str, Any]] = []

    for (
        segment,
        track,
        speaker,
    ) in annotation.itertracks(
        yield_label=True
    ):

        rows.append(
            {
                "start": round(
                    float(segment.start),
                    6,
                ),
                "end": round(
                    float(segment.end),
                    6,
                ),
                "duration": round(
                    float(
                        segment.end
                        - segment.start
                    ),
                    6,
                ),
                "speaker": str(speaker),
                "track": str(track),
            }
        )

    return rows


def write_outputs(
    annotation: Any,
    audio: Path,
    prefix: Path,
    args: argparse.Namespace,
) -> None:

    rttm_path = prefix.with_suffix(
        ".rttm"
    )

    csv_path = prefix.with_suffix(
        ".csv"
    )

    json_path = prefix.with_suffix(
        ".json"
    )

    existing = [
        path
        for path in (
            rttm_path,
            csv_path,
            json_path,
        )
        if path.exists()
    ]

    if existing and not args.overwrite:
        raise FileExistsError(
            "Output exists; use --overwrite: "
            + ", ".join(
                str(path)
                for path in existing
            )
        )

    # =========================================================
    # RTTM
    # =========================================================

    with rttm_path.open(
        "w",
        encoding="utf-8",
    ) as stream:

        annotation.write_rttm(
            stream
        )

    # =========================================================
    # CSV
    # =========================================================

    rows = rows_from_annotation(
        annotation
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "start",
                "end",
                "duration",
                "speaker",
                "track",
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    # =========================================================
    # JSON
    # =========================================================

    checkpoint = (
        str(args.checkpoint.resolve())
        if args.checkpoint is not None
        else None
    )

    payload = {
        "audio": str(audio),
        "uri": audio.stem,
        "checkpoint": checkpoint,
        "segmentation_source": (
            "fine_tuned_checkpoint"
            if args.checkpoint is not None
            else "base_pipeline"
        ),
        "base_pipeline": args.base_pipeline,
        "num_detected_speakers": len(
            annotation.labels()
        ),
        "speakers": [
            str(label)
            for label in annotation.labels()
        ],
        "segments": rows,
    }

    json_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"RTTM: {rttm_path}",
        flush=True,
    )

    print(
        f"CSV:  {csv_path}",
        flush=True,
    )

    print(
        f"JSON: {json_path}",
        flush=True,
    )


def process_one(
    pipeline: Pipeline,
    audio: Path,
    prefix: Path,
    args: argparse.Namespace,
    kwargs: dict[str, int],
) -> None:

    print(
        f"\nProcessing {audio}",
        flush=True,
    )

    file = {
        "uri": audio.stem,
        "audio": str(audio),
    }

    # =========================================================
    # Diarization
    # =========================================================

    if args.no_progress:

        output = pipeline(
            file,
            **kwargs,
        )

    else:

        with ProgressHook() as hook:

            output = pipeline(
                file,
                hook=hook,
                **kwargs,
            )

    # =========================================================
    # Obtain Annotation
    #
    # pyannote.audio 4.x may return DiarizeOutput.
    # pyannote.audio 3.x normally returns Annotation.
    # =========================================================

    if hasattr(
        output,
        "speaker_diarization",
    ):
        annotation = (
            output.speaker_diarization
        )

    else:
        annotation = output

    speakers = annotation.labels()

    print(
        f"Detected speakers: "
        f"{len(speakers)} "
        f"({', '.join(map(str, speakers))})",
        flush=True,
    )

    # =========================================================
    # Print segments
    # =========================================================

    for (
        segment,
        _,
        speaker,
    ) in annotation.itertracks(
        yield_label=True
    ):

        print(
            f"{segment.start:9.3f} "
            f"{segment.end:9.3f} "
            f"{speaker}",
            flush=True,
        )

    # =========================================================
    # Outputs
    # =========================================================

    write_outputs(
        annotation,
        audio,
        prefix,
        args,
    )


def main() -> None:

    args = parse_args()

    validate_args(args)

    # Uncomment if you specifically want to enforce
    # pyannote.audio 3.x.
    #
    # print(
    #     f"pyannote.audio: "
    #     f"{check_pyannote_version()}",
    #     flush=True,
    # )

    device = resolve_device(
        args.device
    )

    print(
        f"Device: {device}",
        flush=True,
    )

    # =========================================================
    # Input
    # =========================================================

    audio_files, input_root = (
        collect_audio(args)
    )

    output_dir = (
        args.output_dir.resolve()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================
    # Pipeline
    # =========================================================

    pipeline = load_pipeline(
        args,
        device,
    )

    kwargs = speaker_kwargs(
        args
    )

    print(
        f"Speaker constraints: "
        f"{kwargs or 'automatic'}",
        flush=True,
    )

    if args.checkpoint is None:
        print(
            "Mode: BASELINE",
            flush=True,
        )
    else:
        print(
            "Mode: FINE-TUNED SEGMENTATION",
            flush=True,
        )

    # =========================================================
    # Process files
    # =========================================================

    failures: list[
        dict[str, str]
    ] = []

    for index, audio in enumerate(
        audio_files,
        start=1,
    ):

        print(
            f"\n========== "
            f"{index}/{len(audio_files)} "
            f"==========",
            flush=True,
        )

        prefix = destination_prefix(
            audio,
            output_dir,
            input_root,
        )

        try:

            process_one(
                pipeline,
                audio,
                prefix,
                args,
                kwargs,
            )

        except Exception as error:

            if not args.continue_on_error:
                raise

            traceback.print_exc()

            failures.append(
                {
                    "audio": str(audio),
                    "error": (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                }
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =========================================================
    # Failures
    # =========================================================

    if failures:

        failure_path = (
            output_dir
            / "inference_failures.json"
        )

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
            f"Completed with "
            f"{len(failures)} failures: "
            f"{failure_path}",
            flush=True,
        )

        sys.exit(1)

    print(
        "\nInference completed successfully.",
        flush=True,
    )


if __name__ == "__main__":
    main()