#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf


AUDIO_EXTENSIONS = (
    ".wav",
    ".flac",
    ".ogg",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare existing train/dev audio and RTTM folders "
            "for pyannote speaker diarization fine-tuning."
        )
    )

    parser.add_argument(
        "--train-audio-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--train-rttm-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dev-audio-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dev-rttm-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset"),
    )

    return parser.parse_args()


def find_audio(audio_dir: Path, uri: str) -> Path:
    matches = []

    for extension in AUDIO_EXTENSIONS:
        candidate = audio_dir / f"{uri}{extension}"

        if candidate.is_file():
            matches.append(candidate)

    if not matches:
        raise FileNotFoundError(
            f"No se encontró audio para '{uri}' en {audio_dir}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Se encontraron varios audios para '{uri}': {matches}"
        )

    return matches[0]


def normalize_rttm(
    source_path: Path,
    destination_path: Path,
    expected_uri: str,
) -> int:
    normalized_lines: list[str] = []

    with source_path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            fields = line.split()

            if len(fields) != 10:
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    f"el RTTM debe tener 10 columnas; "
                    f"se encontraron {len(fields)}."
                )

            if fields[0] != "SPEAKER":
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    f"tipo RTTM no soportado: {fields[0]}"
                )

            try:
                start = float(fields[3])
                duration = float(fields[4])
            except ValueError as error:
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    "inicio o duración no numéricos."
                ) from error

            if start < 0:
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    f"inicio negativo: {start}"
                )

            if duration <= 0:
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    f"duración no válida: {duration}"
                )

            speaker = fields[7]

            if speaker in {"", "<NA>", "NA"}:
                raise ValueError(
                    f"{source_path}:{line_number}: "
                    "identificador de hablante no válido."
                )

            # audio10_ref.rttm debe tener URI interno audio10.
            fields[1] = expected_uri

            normalized_lines.append(" ".join(fields))

    if not normalized_lines:
        raise ValueError(
            f"{source_path} no contiene segmentos SPEAKER."
        )

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination_path.write_text(
        "\n".join(normalized_lines) + "\n",
        encoding="utf-8",
    )

    return len(normalized_lines)


def prepare_split(
    split_name: str,
    audio_dir: Path,
    rttm_dir: Path,
    output_dir: Path,
    list_filename: str,
    uem_filename: str,
) -> set[str]:
    if not audio_dir.is_dir():
        raise NotADirectoryError(audio_dir)

    if not rttm_dir.is_dir():
        raise NotADirectoryError(rttm_dir)

    rttm_files = sorted(rttm_dir.glob("*_ref.rttm"))

    if not rttm_files:
        raise RuntimeError(
            f"No se encontraron *_ref.rttm en {rttm_dir}"
        )

    uris: list[str] = []
    seen_uris: set[str] = set()
    uem_lines: list[str] = []

    normalized_rttm_dir = (
        output_dir / "prepared_rttm" / split_name
    )

    for rttm_path in rttm_files:
        uri = rttm_path.stem.removesuffix("_ref")

        if uri in seen_uris:
            raise RuntimeError(
                f"URI duplicado en {split_name}: {uri}"
            )

        seen_uris.add(uri)

        audio_path = find_audio(audio_dir, uri)

        try:
            audio_info = sf.info(str(audio_path))
            audio_duration = float(audio_info.duration)
        except Exception as error:
            raise RuntimeError(
                f"No se pudo obtener la duración de {audio_path}"
            ) from error

        if audio_duration <= 0:
            raise ValueError(
                f"Duración no válida para {audio_path}: "
                f"{audio_duration}"
            )

        output_rttm_path = (
            normalized_rttm_dir / f"{uri}_ref.rttm"
        )

        number_of_segments = normalize_rttm(
            source_path=rttm_path,
            destination_path=output_rttm_path,
            expected_uri=uri,
        )

        uris.append(uri)
        uem_lines.append(
            f"{uri} NA 0.000 {audio_duration:.3f}"
        )

        print(
            f"[{split_name}] {uri}: "
            f"{audio_duration:.3f}s, "
            f"{number_of_segments} segmentos"
        )

    uris.sort()
    uem_lines.sort()

    lists_dir = output_dir / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)

    list_path = lists_dir / list_filename
    list_path.write_text(
        "\n".join(uris) + "\n",
        encoding="utf-8",
    )

    uem_path = output_dir / uem_filename
    uem_path.write_text(
        "\n".join(uem_lines) + "\n",
        encoding="utf-8",
    )

    print(f"[{split_name}] Lista: {list_path}")
    print(f"[{split_name}] UEM:   {uem_path}")

    return set(uris)


def main() -> None:
    args = parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_uris = prepare_split(
        split_name="train",
        audio_dir=args.train_audio_dir.resolve(),
        rttm_dir=args.train_rttm_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        list_filename="train.lst",
        uem_filename="train.uem",
    )

    development_uris = prepare_split(
        split_name="dev",
        audio_dir=args.dev_audio_dir.resolve(),
        rttm_dir=args.dev_rttm_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        list_filename="development.lst",
        uem_filename="development.uem",
    )

    overlap = train_uris.intersection(development_uris)

    if overlap:
        examples = ", ".join(sorted(overlap)[:10])

        raise RuntimeError(
            "Hay URI presentes tanto en train como en development: "
            f"{examples}. Los nombres de grabación deben ser únicos "
            "entre particiones."
        )

    print("\nDataset preparado correctamente")
    print(f"Train:       {len(train_uris)} grabaciones")
    print(
        f"Development: {len(development_uris)} grabaciones"
    )


if __name__ == "__main__":
    main()