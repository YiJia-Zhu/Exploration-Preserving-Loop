"""Download the pinned Ouro checkpoint for this project."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
PROJECT_MODEL = ROOT / "models/Ouro-1.4B-Thinking"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_MODEL,
                        help="Download directory inside the project (default: models/Ouro-1.4B-Thinking)")
    args = parser.parse_args()
    model_dir = (ROOT / args.model_dir).resolve()
    if not model_dir.is_relative_to(ROOT) or model_dir == ROOT:
        parser.error(f"The model download directory must be inside {ROOT}: {model_dir}")

    snapshot_download(
        "ByteDance/Ouro-1.4B-Thinking",
        revision="3aaa2224253a92ca45cf2e3d427c360e1ef9c93d",
        local_dir=model_dir,
        cache_dir=ROOT / ".cache/huggingface/hub",
        allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "README.md"],
        token=False,
        max_workers=4,
    )
    print(f"Project model: {model_dir}")


if __name__ == "__main__":
    main()
