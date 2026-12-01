"""Train RAD-OPD or LoopOPD with the single-GPU verl engine."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from ep_loop.config import DEFAULT_CONFIG, assets_status, load_config, validate_training_config
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Defaults to the current main proposal")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda"])
    parser.add_argument("--show-config", action="store_true", help="Resolve/validate configuration without loading models")
    parser.add_argument("--check-assets", action="store_true", help="Check pinned local model and dataset without starting training")
    parser.add_argument("--resume", type=Path,help="Complete checkpoint directory, including optimizer and per-rank RNG")
    parser.add_argument("--stop-after-updates", type=int,help="Stop at this absolute completed update; retain the configured final target")
    args = parser.parse_args()
    config = validate_training_config(load_config(args.config))
    if args.show_config or args.check_assets:
        result = assets_status(config, Path(__file__).resolve().parents[1]) if args.check_assets else config
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.check_assets and not result["ready"]:
            raise SystemExit(2)
        return
    if not args.output:
        parser.error("--output is required for training")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    from ep_loop.fastpath.verl_training import train
    train(config, args.output, args.device, args.resume, args.stop_after_updates)


if __name__ == "__main__":
    main()
