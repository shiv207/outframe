#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
python=.venv/bin/python

case "${1:-}" in
    "") wheel=cpu ;;
    --cuda) wheel=cu128 ;;
    *) echo "Usage: $0 [--cuda]" >&2; exit 2 ;;
esac

if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [--cuda]" >&2
    exit 2
fi

platform=$(uname -s)
if [ "$wheel" = cu128 ] && [ "$platform" != Linux ]; then
    echo "The CUDA option requires Linux and an NVIDIA GPU." >&2
    exit 2
fi

if [ ! -x "$python" ]; then
    uv sync --locked --python 3.12
fi

if [ "$platform" = Linux ]; then
    uv pip install --python "$python" --index-url "https://download.pytorch.org/whl/$wheel" \
        "torch==2.10.0+$wheel" "torchvision==0.25.0+$wheel"
else
    uv pip install --python "$python" 'torch==2.10.0' 'torchvision==0.25.0'
fi

# Only the DA3 inference imports. Upstream packaging also lists its exporters,
# web server, and xformers, which this installation does not need.
uv pip install --python "$python" \
    'addict==2.4.0' 'einops==0.8.2' 'huggingface-hub==2.5.0' 'imageio==2.38.2' \
    'omegaconf==2.4.0' 'safetensors==0.8.0' 'tqdm==4.70.1'
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT HUP INT TERM
archive="$source_dir/depth-anything-3.tar.gz"
revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
checksum=98aa2dd53ab44b96cef5190ae4841c6ae51797d099b784e08e12a1a55bd3a69b
curl --fail --location --retry 2 --output "$archive" \
    "https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/$revision"
"$python" - "$archive" "$checksum" <<'PYTHON'
import hashlib
import sys

path, expected = sys.argv[1:]
with open(path, "rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != expected:
    raise SystemExit("DA3 source archive checksum mismatch")
PYTHON
tar -xzf "$archive" -C "$source_dir"
uv pip install --python "$python" --no-deps "$source_dir/Depth-Anything-3-$revision"
