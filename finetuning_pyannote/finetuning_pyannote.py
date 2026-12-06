from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from types import MethodType

# Conservative defaults for native libraries.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONFAULTHANDLER", "1")
os.environ.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")

import faulthandler
faulthandler.enable(all_threads=True)

import torch
from torch.optim import Adam

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from lightning.pytorch.loggers import CSVLogger
except ImportError:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from pytorch_lightning.loggers import CSVLogger

from pyannote.audio import Model
from pyannote.audio.tasks import SpeakerDiarization
from pyannote.database import FileFinder, registry
from huggingface_hub import hf_hub_download


AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the HiTZ pyannote segmentation model for Basque/Euskera "
            "speaker diarization using train/dev RTTM annotations."
        )
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help=(
            "Directory containing lists/, prepared_rttm/, train.uem, "
            "and development.uem."
        ),
    )
    parser.add_argument(
        "--train-audio-dir",
        type=Path,
        required=True,
        help="Directory containing training audio files.",
    )
    parser.add_argument(
        "--dev-audio-dir",
        type=Path,
        required=True,
        help="Directory containing development audio files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pyannote_segmentation_finetuned"),
    )

    # HiTZ publishes Lightning .ckpt files rather than pytorch_model.bin.
    # Therefore we download/load the selected checkpoint explicitly.
    parser.add_argument(
        "--pretrained-repo",
        default="HiTZ/pyannote-segmentation-3.0-RTVE",
        help="Hugging Face repository containing the HiTZ segmentation checkpoints.",
    )
    parser.add_argument(
        "--pretrained-checkpoint-file",
        choices=("seg_CONF.ckpt", "seg_FA.ckpt", "seg_MISS.ckpt"),
        default="seg_CONF.ckpt",
        help=(
            "HiTZ checkpoint used as the starting point. For a controlled "
            "baseline-vs-finetuned comparison, use the same checkpoint at inference."
        ),
    )
    parser.add_argument(
        "--pretrained-local-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional local HiTZ .ckpt. When provided, Hugging Face download is skipped."
        ),
    )

    parser.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN"),
        help="Defaults to the HF_TOKEN environment variable.",
    )

    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--gradient-clip-val", type=float, default=0.5)
    parser.add_argument("--accumulate-grad-batches", type=int, default=1)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=("32", "16-mixed", "bf16-mixed"),
        default="32",
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate the dataset and protocol, then stop.",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run one training and one validation batch.",
    )

    return parser.parse_args()


def yaml_scalar(value: str | Path) -> str:
    return json.dumps(str(value))


def read_uri_list(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)

    uris = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    if not uris:
        raise RuntimeError(f"URI list is empty: {path}")

    duplicates = sorted({uri for uri in uris if uris.count(uri) > 1})
    if duplicates:
        raise RuntimeError(
            f"Duplicated URIs in {path}: {', '.join(duplicates[:10])}"
        )

    return uris


def find_audio(audio_dir: Path, uri: str) -> Path:
    matches = [
        audio_dir / f"{uri}{extension}"
        for extension in AUDIO_EXTENSIONS
        if (audio_dir / f"{uri}{extension}").is_file()
    ]

    if not matches:
        raise FileNotFoundError(
            f"No audio found for URI '{uri}' in {audio_dir}."
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Several audio files match URI '{uri}': "
            + ", ".join(str(path) for path in matches)
        )

    return matches[0]


def validate_rttm(rttm_path: Path, expected_uri: str) -> None:
    if not rttm_path.is_file():
        raise FileNotFoundError(rttm_path)

    segment_count = 0

    with rttm_path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            fields = line.split()

            if len(fields) != 10:
                raise ValueError(
                    f"{rttm_path}:{line_number}: expected 10 RTTM columns, "
                    f"found {len(fields)}."
                )

            if fields[0] != "SPEAKER":
                raise ValueError(
                    f"{rttm_path}:{line_number}: expected SPEAKER record."
                )

            if fields[1] != expected_uri:
                raise ValueError(
                    f"{rttm_path}:{line_number}: internal URI is "
                    f"'{fields[1]}', expected '{expected_uri}'."
                )

            try:
                start = float(fields[3])
                duration = float(fields[4])
            except ValueError as error:
                raise ValueError(
                    f"{rttm_path}:{line_number}: invalid start or duration."
                ) from error

            if start < 0 or duration <= 0:
                raise ValueError(
                    f"{rttm_path}:{line_number}: invalid segment "
                    f"start={start}, duration={duration}."
                )

            if fields[7] in {"", "NA", "<NA>"}:
                raise ValueError(
                    f"{rttm_path}:{line_number}: missing speaker label."
                )

            segment_count += 1

    if segment_count == 0:
        raise ValueError(f"No SPEAKER segments found in {rttm_path}.")


def resolve_rttm_split_dir(dataset_dir: Path, split: str) -> Path:
    candidates = []

    if split == "train":
        candidates = [
            dataset_dir / "prepared_rttm" / "train",
        ]
    else:
        candidates = [
            dataset_dir / "prepared_rttm" / "dev",
            dataset_dir / "prepared_rttm" / "development",
        ]

    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate RTTM split directory. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def validate_split(
    split_name: str,
    uri_list_path: Path,
    audio_dir: Path,
    rttm_dir: Path,
) -> set[str]:
    uris = read_uri_list(uri_list_path)
    audio_dir = audio_dir.resolve()

    if not audio_dir.is_dir():
        raise NotADirectoryError(audio_dir)

    print(f"\n[stage] Validating {split_name}: {len(uris)} recordings", flush=True)

    for index, uri in enumerate(uris, start=1):
        audio_path = find_audio(audio_dir, uri)
        rttm_path = rttm_dir / f"{uri}_ref.rttm"
        validate_rttm(rttm_path, uri)

        if index <= 5:
            print(
                f"  {uri}: audio={audio_path.name}, rttm={rttm_path.name}",
                flush=True,
            )

    if len(uris) > 5:
        print(f"  ... {len(uris) - 5} additional recordings", flush=True)

    return set(uris)


def create_database_yml(
    output_path: Path,
    train_audio_dir: Path,
    dev_audio_dir: Path,
    train_list: Path,
    development_list: Path,
    train_rttm_dir: Path,
    development_rttm_dir: Path,
    train_uem: Path,
    development_uem: Path,
) -> None:
    audio_patterns = []

    for audio_dir in (train_audio_dir.resolve(), dev_audio_dir.resolve()):
        for extension in AUDIO_EXTENSIONS:
            audio_patterns.append(
                f"    - {yaml_scalar(audio_dir / ('{uri}' + extension))}"
            )

    content = "\n".join(
        [
            "Databases:",
            "  CustomDiarization:",
            *audio_patterns,
            "",
            "Protocols:",
            "  CustomDiarization:",
            "    SpeakerDiarization:",
            "      Main:",
            "        scope: file",
            "        train:",
            f"          uri: {yaml_scalar(train_list)}",
            (
                "          annotation: "
                f"{yaml_scalar(train_rttm_dir / '{uri}_ref.rttm')}"
            ),
            f"          annotated: {yaml_scalar(train_uem)}",
            "        development:",
            f"          uri: {yaml_scalar(development_list)}",
            (
                "          annotation: "
                f"{yaml_scalar(development_rttm_dir / '{uri}_ref.rttm')}"
            ),
            f"          annotated: {yaml_scalar(development_uem)}",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def load_and_validate_protocol(database_yml: Path):
    registry.load_database(str(database_yml))

    protocol = registry.get_protocol(
        "CustomDiarization.SpeakerDiarization.Main",
        preprocessors={"audio": FileFinder()},
    )

    for split_name, iterator in (
        ("train", protocol.train()),
        ("development", protocol.development()),
    ):
        files = list(iterator)

        if not files:
            raise RuntimeError(f"Protocol split '{split_name}' is empty.")

        print(
            f"[stage] Protocol {split_name}: {len(files)} recordings",
            flush=True,
        )

        for current_file in files[:3]:
            annotation = current_file["annotation"]
            annotated = current_file["annotated"]
            audio = current_file["audio"]

            print(
                f"  URI={current_file['uri']} | audio={audio} | "
                f"segments={len(annotation)} | annotated={annotated.extent()}",
                flush=True,
            )

    return protocol


def configure_optimizer(self):
    return Adam(
        self.parameters(),
        lr=self._finetuning_learning_rate,
    )


def resolve_pretrained_checkpoint(
    args: argparse.Namespace,
) -> Path:
    """Resolve the actual HiTZ Lightning checkpoint used to initialize training.

    The HiTZ repository does not expose a root-level ``pytorch_model.bin`` that
    ``Model.from_pretrained(repo_id)`` can discover automatically. Instead it
    publishes explicit Lightning checkpoints (seg_CONF/seg_FA/seg_MISS).
    """

    if args.pretrained_local_checkpoint is not None:
        checkpoint = args.pretrained_local_checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Local pretrained checkpoint not found: {checkpoint}"
            )
        print(
            f"[stage] Using local pretrained checkpoint: {checkpoint}",
            flush=True,
        )
        return checkpoint

    print(
        "[stage] Downloading HiTZ pretrained checkpoint: "
        f"{args.pretrained_repo}/{args.pretrained_checkpoint_file}",
        flush=True,
    )

    checkpoint = hf_hub_download(
        repo_id=args.pretrained_repo,
        filename=args.pretrained_checkpoint_file,
        token=args.hf_token or None,
    )

    checkpoint = Path(checkpoint).resolve()
    print(f"[stage] Pretrained checkpoint: {checkpoint}", flush=True)
    return checkpoint


def main() -> None:
    args = parse_args()

    # HF_TOKEN is optional for public repositories. If your environment or
    # repository access requires authentication, export HF_TOKEN or pass --hf-token.

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")

    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not dataset_dir.is_dir():
        raise NotADirectoryError(dataset_dir)

    train_list = dataset_dir / "lists" / "train.lst"
    development_list = dataset_dir / "lists" / "development.lst"
    train_uem = dataset_dir / "train.uem"
    development_uem = dataset_dir / "development.uem"

    for required_file in (
        train_list,
        development_list,
        train_uem,
        development_uem,
    ):
        if not required_file.is_file():
            raise FileNotFoundError(required_file)

    train_rttm_dir = resolve_rttm_split_dir(dataset_dir, "train")
    development_rttm_dir = resolve_rttm_split_dir(dataset_dir, "development")

    train_uris = validate_split(
        split_name="train",
        uri_list_path=train_list,
        audio_dir=args.train_audio_dir,
        rttm_dir=train_rttm_dir,
    )

    development_uris = validate_split(
        split_name="development",
        uri_list_path=development_list,
        audio_dir=args.dev_audio_dir,
        rttm_dir=development_rttm_dir,
    )

    overlap = train_uris & development_uris
    if overlap:
        raise RuntimeError(
            "The same URI appears in train and development: "
            + ", ".join(sorted(overlap)[:10])
        )

    protocol_dir = output_dir / "protocol"
    database_yml = protocol_dir / "database.yml"

    create_database_yml(
        output_path=database_yml,
        train_audio_dir=args.train_audio_dir,
        dev_audio_dir=args.dev_audio_dir,
        train_list=train_list.resolve(),
        development_list=development_list.resolve(),
        train_rttm_dir=train_rttm_dir,
        development_rttm_dir=development_rttm_dir,
        train_uem=train_uem.resolve(),
        development_uem=development_uem.resolve(),
    )

    protocol = load_and_validate_protocol(database_yml)

    if args.prepare_only:
        print(
            "\nDataset and protocol validated successfully.",
            flush=True,
        )
        print(f"Generated database.yml: {database_yml}", flush=True)
        return

    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    cache_path = output_dir / "cache" / "task_metadata.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if args.rebuild_cache and cache_path.exists():
        cache_path.unlink()

    # ------------------------------------------------------------------
    # Load the actual HiTZ .ckpt instead of asking pyannote to look for
    # HiTZ/pyannote-segmentation-3.0-RTVE/pytorch_model.bin.
    # ------------------------------------------------------------------
    pretrained_checkpoint = resolve_pretrained_checkpoint(args)

    print(
        f"\n[stage] Loading pretrained HiTZ segmentation checkpoint: "
        f"{pretrained_checkpoint}",
        flush=True,
    )

    model = Model.from_pretrained(str(pretrained_checkpoint))

    if model is None:
        raise RuntimeError(
            f"Could not load pretrained checkpoint '{pretrained_checkpoint}'."
        )

    print(
        "[stage] Model specifications: "
        f"duration={float(model.specifications.duration):.2f}s, "
        f"powerset={bool(model.specifications.powerset)}",
        flush=True,
    )

    task = SpeakerDiarization(
        protocol=protocol,
        cache=str(cache_path),
        duration=10.0,
        max_speakers_per_chunk=3,
        max_speakers_per_frame=2,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )

    model.task = task

    print("[stage] Preparing pyannote metadata cache", flush=True)
    model.prepare_data()

    print("[stage] Setting up model and task", flush=True)
    model.setup()

    model._finetuning_learning_rate = args.learning_rate
    model.configure_optimizers = MethodType(
        configure_optimizer,
        model,
    )

    monitor, mode = task.val_monitor
    print(f"[stage] Validation monitor: {monitor} ({mode})", flush=True)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="segmentation-{epoch:03d}",
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        auto_insert_metric_name=False,
        verbose=True,
    )

    callbacks = [
        checkpoint_callback,
        EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=args.patience,
            strict=True,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    logger = CSVLogger(
        save_dir=str(output_dir / "logs"),
        name="segmentation_finetuning",
    )

    use_gpu = torch.cuda.is_available()
    precision: str | int = args.precision if use_gpu else 32

    trainer = pl.Trainer(
        accelerator="gpu" if use_gpu else "cpu",
        devices=args.devices if use_gpu else 1,
        precision=precision,
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        callbacks=callbacks,
        logger=logger,
        deterministic=True,
        log_every_n_steps=10,
        num_sanity_val_steps=0 if args.fast_dev_run else 2,
        fast_dev_run=args.fast_dev_run,
    )

    checkpoint_path = (
        str(args.resume_from.resolve())
        if args.resume_from is not None
        else None
    )

    manifest = {
        "language": "eu",
        "task": "speaker_segmentation_for_diarization",
        "pretrained_repo": args.pretrained_repo,
        "pretrained_checkpoint_file": (
            None
            if args.pretrained_local_checkpoint is not None
            else args.pretrained_checkpoint_file
        ),
        "pretrained_checkpoint_resolved": str(pretrained_checkpoint),
        "dataset_dir": str(dataset_dir),
        "train_audio_dir": str(args.train_audio_dir.resolve()),
        "dev_audio_dir": str(args.dev_audio_dir.resolve()),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "gradient_clip_val": args.gradient_clip_val,
        "accumulate_grad_batches": args.accumulate_grad_batches,
        "precision": args.precision,
        "seed": args.seed,
        "task_duration": 10.0,
        "max_speakers_per_chunk": 3,
        "max_speakers_per_frame": 2,
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("[stage] Starting trainer.fit", flush=True)

    trainer.fit(
        model,
        ckpt_path=checkpoint_path,
    )

    best_checkpoint = checkpoint_callback.best_model_path
    last_checkpoint = checkpoint_callback.last_model_path

    if not args.fast_dev_run:
        if not best_checkpoint:
            raise RuntimeError(
                "Training finished without producing a best checkpoint."
            )

        stable_best = checkpoint_dir / "best.ckpt"
        shutil.copy2(best_checkpoint, stable_best)

        (output_dir / "best_checkpoint.txt").write_text(
            str(stable_best) + "\n",
            encoding="utf-8",
        )

        print("\nTraining completed", flush=True)
        print(f"Best checkpoint: {stable_best}", flush=True)
        print(f"Last checkpoint: {last_checkpoint}", flush=True)
    else:
        print("\nFast development run completed successfully.", flush=True)

    print(f"Protocol: {database_yml}", flush=True)


if __name__ == "__main__":
    main()