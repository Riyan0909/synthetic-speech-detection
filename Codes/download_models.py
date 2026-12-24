"""Fetch the project's large upstream checkpoints and verify their contents."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_DIR = Path(__file__).resolve().parents[1] / "speech_models"
DEPLOYED_MODEL = (
    "tropa_antideepfake.onnx",
    "https://huggingface.co/ali-kuba/tropa-voice-mini-onnx/resolve/"
    "25f5b204da15e552c35e4a35cbdc2667b3d7f8eb/model_int8.onnx",
    "3fbd370c4087895574ea9c8b4f8651b6888a117fe044cbda88825766fe7baefe",
)
XLSR_MODEL = (
    "xlsr_antideepfake.onnx",
    "https://huggingface.co/Tamarillo/voice-deepfake-guard-base/resolve/"
    "6105a3ad3f242b839f1faaa870260406965d23fa/onnx/model_quantized.onnx",
    "b516992c4d866942045d788c33455e2c3fa06bb2d3a5c5ffbf72905af0e45569",
)


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_checkpoint(filename, url, checksum):
    target = MODEL_DIR / filename
    if target.is_file() and sha256_file(target) == checksum:
        print(f"Verified {target.name}")
        return

    print(f"Downloading {target.name}", flush=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        if sha256_file(temporary) != checksum:
            raise ValueError(f"Checksum mismatch for {target.name}.")
        temporary.replace(target)
        print(f"Verified {target.name}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-models", action="store_true", help="Also retrieve the optional XLS-R checkpoint."
    )
    arguments = parser.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    try:
        fetch_checkpoint(*DEPLOYED_MODEL)
        if arguments.benchmark_models:
            fetch_checkpoint(*XLSR_MODEL)
    except (OSError, ValueError) as error:
        print(f"Model setup failed. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
