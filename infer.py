#!/usr/bin/env python3
"""Run RGB-to-hyperspectral reconstruction for one image.

The script supports two model formats:

1. A fastai exported learner, created with `learn.export(...)`.
2. A raw fastai `.pth` weight file, loaded by rebuilding the MXR-U-Net model.

Outputs are saved as an H x W x 31 cube in `.tif`, `.npy`, or `.mat` format.
"""

import argparse
import json
from pathlib import Path

import numpy as np


N_BANDS = 31

NORMALIZATION_STATS = {
    "clean": ([0.1801, 0.1821, 0.1468], [0.1220, 0.1245, 0.1171]),
    "realworld": ([0.1859, 0.1794, 0.1533], [0.1244, 0.1235, 0.1181]),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict a 31-band hyperspectral cube from one RGB image."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to the RGB input image, for example images/example.png.",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output path. Supported extensions: .tif, .tiff, .npy, .mat. "
        "Defaults to <input_stem>_hs.tif next to the input image.",
    )

    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--export",
        help="Path to a fastai exported learner .pkl file. This is the easiest "
        "format to use for inference.",
    )
    model_group.add_argument(
        "--weights",
        help="Path to a raw fastai .pth model weight file from learn.save(...).",
    )

    parser.add_argument(
        "--arch",
        default="mxresnet34",
        choices=["resnet34", "resnet50", "mxresnet18", "mxresnet34", "mxresnet50"],
        help="Model encoder architecture. Required only when using --weights.",
    )
    parser.add_argument(
        "--dataset",
        default="clean",
        choices=["clean", "realworld"],
        help="Normalization statistics to use for raw --weights inference.",
    )
    parser.add_argument(
        "--sa_blur",
        action="store_true",
        help="Use the self-attention/blur U-Net options. Set this if the weights "
        "were trained with --sa_blur.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for inference. Defaults to CUDA when available.",
    )
    parser.add_argument(
        "--preview",
        help="Optional PNG preview path. Saves the first three predicted spectral "
        "bands as a quick-look RGB image.",
    )
    parser.add_argument(
        "--metadata",
        help="Optional JSON path for metadata about the inference run.",
    )
    return parser.parse_args()


def resolve_output_path(input_path, output_path):
    if output_path:
        return Path(output_path)
    return input_path.with_name(f"{input_path.stem}_hs.tif")


def resolve_device(device_name):
    import torch

    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(device_name)


def tensor_to_cube(prediction):
    """Convert a model prediction tensor into an H x W x 31 float32 cube."""
    import torch

    if hasattr(prediction, "data"):
        prediction = prediction.data
    if not isinstance(prediction, torch.Tensor):
        prediction = torch.as_tensor(prediction)
    prediction = prediction.detach().float().cpu()

    if prediction.ndim == 4:
        if prediction.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got tensor shape {tuple(prediction.shape)}")
        prediction = prediction[0]

    if prediction.ndim != 3:
        raise ValueError(f"Expected a 3D prediction tensor, got shape {tuple(prediction.shape)}")

    if prediction.shape[0] == N_BANDS:
        cube = prediction.clamp(0, 1).permute(1, 2, 0).numpy()
    elif prediction.shape[-1] == N_BANDS:
        cube = prediction.clamp(0, 1).numpy()
    else:
        raise ValueError(
            f"Expected {N_BANDS} spectral bands, got tensor shape {tuple(prediction.shape)}"
        )

    return cube.astype(np.float32, copy=False)


def load_rgb_tensor(input_path, device, dataset):
    """Load an RGB image and apply the same channel normalization used in training."""
    import torch
    from PIL import Image

    image = Image.open(input_path).convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)

    mean, std = NORMALIZATION_STATS[dataset]
    mean = torch.tensor(mean, dtype=tensor.dtype, device=device)[None, :, None, None]
    std = torch.tensor(std, dtype=tensor.dtype, device=device)[None, :, None, None]
    return (tensor - mean) / std, image.size[::-1]


def get_architecture(arch):
    from fastai.vision import models
    from mish.mxresnet import mxresnet18, mxresnet34, mxresnet50

    def mxr18(pretrained=False):
        return mxresnet18(pretrained=False)

    def mxr34(pretrained=False):
        return mxresnet34(pretrained=False)

    def mxr50(pretrained=False):
        return mxresnet50(pretrained=False)

    architectures = {
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "mxresnet18": mxr18,
        "mxresnet34": mxr34,
        "mxresnet50": mxr50,
    }
    return architectures[arch]


def load_state_dict(model, weights_path, device):
    import torch

    state = torch.load(str(weights_path), map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Could not read a state dict from {weights_path}")

    # Accept DataParallel checkpoints without requiring callers to edit keys.
    if any(key.startswith("module.") for key in state.keys()):
        state = {key.replace("module.", "", 1): value for key, value in state.items()}
    model.load_state_dict(state)


def predict_with_weights(args, input_path, device):
    import torch
    from fastai.vision import NormType
    from fastai.vision.learner import create_body
    from fastai.vision.models.unet import DynamicUnet

    input_tensor, image_hw = load_rgb_tensor(input_path, device, args.dataset)
    body = create_body(get_architecture(args.arch), pretrained=False)
    model = DynamicUnet(
        body,
        n_classes=N_BANDS,
        img_size=image_hw,
        blur=True,
        self_attention=args.sa_blur,
        norm_type=NormType.Weight,
    ).to(device)
    load_state_dict(model, Path(args.weights), device)
    model.eval()

    with torch.no_grad():
        prediction = model(input_tensor)
    return tensor_to_cube(prediction)


def predict_with_export(args, input_path, device):
    import torch
    from fastai.torch_core import defaults
    from fastai.vision import load_learner, open_image

    defaults.device = device
    export_path = Path(args.export)
    learner = load_learner(export_path.parent, file=export_path.name)
    learner.model.to(device)
    learner.model.eval()

    with torch.no_grad():
        prediction = learner.predict(open_image(input_path))[1]
    return tensor_to_cube(prediction)


def save_cube(cube, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".npy":
        np.save(str(output_path), cube)
    elif suffix in {".tif", ".tiff"}:
        import tifffile

        tifffile.imwrite(str(output_path), cube)
    elif suffix == ".mat":
        try:
            import hdf5storage

            hdf5storage.write({u"cube": cube}, ".", str(output_path), matlab_compatible=True)
        except ImportError:
            from scipy.io import savemat

            savemat(str(output_path), {"cube": cube})
    else:
        raise ValueError(
            f"Unsupported output extension '{suffix}'. Use .tif, .tiff, .npy, or .mat."
        )


def save_preview(cube, preview_path):
    from PIL import Image

    preview_path = Path(preview_path)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview = np.clip(cube[:, :, :3], 0, 1)
    preview = (preview * 255).round().astype(np.uint8)
    Image.fromarray(preview, mode="RGB").save(str(preview_path))


def save_metadata(args, input_path, output_path, cube, metadata_path, device):
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "input": str(input_path),
        "output": str(output_path),
        "shape": list(cube.shape),
        "bands": N_BANDS,
        "device": str(device),
        "model_format": "export" if args.export else "weights",
        "model": args.export or args.weights,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    output_path = resolve_output_path(input_path, args.output)
    device = resolve_device(args.device)

    if args.export:
        cube = predict_with_export(args, input_path, device)
    else:
        cube = predict_with_weights(args, input_path, device)

    save_cube(cube, output_path)
    if args.preview:
        save_preview(cube, args.preview)
    if args.metadata:
        save_metadata(args, input_path, output_path, cube, args.metadata, device)

    print(f"Saved hyperspectral cube: {output_path}")
    print(f"Cube shape: {cube.shape[0]} x {cube.shape[1]} x {cube.shape[2]}")


if __name__ == "__main__":
    main()
