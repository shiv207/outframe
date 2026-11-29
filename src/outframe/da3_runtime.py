"""Portable inference using the pinned Depth Anything 3 Small network."""

import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from depth_anything_3.specs import Prediction
    from numpy.typing import NDArray

DA3_MODEL = "depth-anything/DA3-SMALL"
DA3_REVISION = "e08cab65ca0ec38e7826075418411ab90cab4da3"
DA3_WEIGHTS_SHA256 = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"

# The published checkpoint omits LayerNorm parameters in this unused ray head.
_UNUSED_RAY_KEYS = {
    f"head.scratch.output_conv2_aux.{stage}.2.{parameter}"
    for stage in (1, 2, 3)
    for parameter in ("weight", "bias")
}


def _weights_path() -> Path:
    override = os.environ.get("OUTFRAME_DA3_WEIGHTS")
    if override:
        weights = Path(override).expanduser()
        try:
            with weights.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError as exc:
            raise RuntimeError(f"Could not read DA3 weights at {weights}") from exc
        if digest != DA3_WEIGHTS_SHA256:
            raise RuntimeError("OUTFRAME_DA3_WEIGHTS must match the pinned DA3-SMALL checkpoint")
        return weights

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    try:
        return Path(hf_hub_download(DA3_MODEL, "model.safetensors", revision=DA3_REVISION))
    except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
        raise RuntimeError(
            "Could not obtain DA3-SMALL weights. Check network access or set OUTFRAME_DA3_WEIGHTS."
        ) from exc


def predict(images: list["NDArray[np.uint8]"], *, resolution: int, device: str) -> "Prediction":
    """Estimate aligned optical-axis depth, confidence and world-to-camera poses."""
    try:
        import torch
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from depth_anything_3.utils.io.output_processor import OutputProcessor
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Install the DA3 backend with scripts/install-da3.sh") from exc

    # The high-level upstream API eagerly imports PyCOLMAP, which loads a
    # second OpenMP runtime alongside PyTorch on macOS.
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference requires a CUDA-enabled PyTorch install and NVIDIA GPU")
    if target.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    model = create_object(load_config(MODEL_REGISTRY["da3-small"])).eval()
    weights = load_file(_weights_path())
    missing, unexpected = model.load_state_dict(
        {key.removeprefix("model."): tensor for key, tensor in weights.items()}, strict=False
    )
    if unexpected or set(missing) - _UNUSED_RAY_KEYS:
        raise RuntimeError(f"DA3 checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del weights

    batch, _, _ = InputProcessor()(images, process_res=resolution, num_workers=1)
    model.to(target)
    device_input = batch[None].to(target)
    precision = nullcontext()
    if target.type == "cuda":
        with torch.cuda.device(target):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        precision = torch.autocast("cuda", dtype=dtype)
    with torch.inference_mode(), precision:
        output = model(device_input, export_feat_layers=[], use_ray_pose=False, ref_view_strategy="first")
    # NumPy cannot represent bfloat16. The upstream converter calls .numpy()
    # directly for these camera and image outputs.
    for key in ("depth", "conf", "extrinsics", "intrinsics", "sky"):
        if key in output and output[key] is not None and output[key].dtype == torch.bfloat16:
            output[key] = output[key].float()
    prediction = OutputProcessor()(output)

    normalization = InputProcessor.NORMALIZE
    rgb = batch.permute(0, 2, 3, 1).numpy()
    rgb = rgb * np.asarray(normalization.std) + np.asarray(normalization.mean)
    prediction.processed_images = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
    return prediction
