"""Command line entry point for the complete diarization pipeline."""
import argparse
import json
import shlex
from pathlib import Path

from config import load_config
from stages import build_stages, check_inputs
from runner import Runner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "fit", "evaluate", "predict", "prepare", "finetune"))
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--split", choices=("train", "dev", "test"))
    parser.add_argument("--audio", type=Path, help="Diarize one WAV file with frozen models; predict only")
    parser.add_argument("--output-dir", type=Path, help="Override the pipeline output directory")
    parser.add_argument("--plan", action="store_true", help="Print stage commands without loading models or creating outputs")
    parser.add_argument("--check", action="store_true", help="Check external input paths without running models")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed stages and restart failed stages")
    args = parser.parse_args(argv)
    if args.command in ("predict", "evaluate") and args.split == "train":
        parser.error("Use held-out dev/test for frozen inference; train is used only by fit")
    if args.audio and (args.command != "predict" or args.split is not None):
        parser.error("--audio is used with predict, without --split")
    try:
        config = load_config(args.config)
        audio = args.audio.expanduser().resolve() if args.audio else None
        if audio:
            if audio.suffix.lower() != ".wav" or any(c.isspace() for c in audio.stem):
                raise ValueError("Use a WAV file with a recording name without spaces, such as meeting_01.wav")
            if not args.plan and not audio.is_file():
                raise FileNotFoundError(audio)
            config["work_dir"] = str(Path(config["work_dir"]).parent / audio.stem)
        if args.output_dir:
            config["work_dir"] = str(args.output_dir.expanduser().resolve())
        if audio and (Path(config["work_dir"]) == audio or Path(config["work_dir"]) in audio.parents):
            raise ValueError("Use a separate output directory, not the input audio directory")
        stages = build_stages(config, args.command, args.split, audio=audio)
        if args.plan:
            for stage in stages:
                print(stage.name + ":\n  " + shlex.join([a.replace("{output}", str(stage.output)) for a in stage.command]))
            return 0
        check_inputs(stages)
        if args.check:
            print(json.dumps({"external_inputs": "present", "planned_stages": len(stages)}, indent=2))
            return 0
        runner = Runner(config["work_dir"], config, args.resume)
        for stage in stages:
            runner.run(stage)
        print("Pipeline completed: " + config["work_dir"], flush=True)
        if audio:
            print("Final RTTM: " + str(Path(config["work_dir"]) / "final/single_predict" / (audio.stem + ".rttm")), flush=True)
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
