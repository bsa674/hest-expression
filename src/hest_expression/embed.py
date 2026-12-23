import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from transformers import ViTModel

from hest_expression.data.loader import IDC_PATIENTS, load_slide
from hest_expression.manifest import REPO, write_manifest

PHIKON = "owkin/phikon"
H_OPTIMUS = "bioptimus/H-optimus-0"
REVISIONS = {
    PHIKON: "057cc0295895c2df3dd7681a89680da6015cbefe",
    H_OPTIMUS: "c0891d98f28e4c6554bae192a6ddd71751e0c03b",
}
# RGB mean and standard deviation each model was trained with.
NORMALISATION = {
    # ImageNet, as in Owkin's reference code (HistoSSLscaling, ibot_vit.py).
    PHIKON: ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # From the model card.
    H_OPTIMUS: ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
}


def load_phikon(device: str) -> ViTModel:
    """Load frozen Phikon, refusing weights that only partly match the model."""
    model, info = ViTModel.from_pretrained(
        PHIKON,
        revision=REVISIONS[PHIKON],
        add_pooling_layer=False,
        output_loading_info=True,
    )
    # transformers fills missing weights with random values and only warns.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Phikon weights did not load fully: {info}")
    return model.eval().to(device)


def load_h_optimus(device: str, dtype: torch.dtype = torch.float16) -> torch.nn.Module:
    """Load frozen H-optimus-0, by default in half precision to fit a 6 GB GPU."""
    revision = REVISIONS[H_OPTIMUS]
    # Built without memory, then filled tensor by tensor from the mapped file, so
    # the 4.5 GB of weights never have to fit in RAM.
    with torch.device("meta"):
        model = timm.create_model(
            f"hf-hub:{H_OPTIMUS}@{revision}",
            pretrained=False,
            init_values=1e-5,
            dynamic_img_size=False,
        )
    path = hf_hub_download(H_OPTIMUS, "pytorch_model.bin", revision=revision)
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    weights = {k: v.to(device, dtype) for k, v in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


LOADERS = {"phikon": (PHIKON, load_phikon), "h-optimus-0": (H_OPTIMUS, load_h_optimus)}


def normalise(
    images: torch.Tensor, mean: Sequence[float], std: Sequence[float]
) -> torch.Tensor:
    """uint8 N x H x W x RGB to normalised float N x RGB x H x W."""
    mean = torch.tensor(mean, device=images.device)
    std = torch.tensor(std, device=images.device)
    return ((images.float() / 255 - mean) / std).permute(0, 3, 1, 2)


@torch.inference_mode()
def embed_images(
    model: torch.nn.Module,
    images: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """CLS embedding of each image in one uint8 N x H x W x RGB batch."""
    weight = next(model.parameters())
    pixels = normalise(torch.from_numpy(images).to(weight.device), mean, std)
    output = model(pixels.to(weight.dtype))
    # timm returns the CLS embedding; transformers returns every token.
    if not isinstance(output, torch.Tensor):
        output = output.last_hidden_state[:, 0]
    embeddings = output.float().cpu().numpy()
    if not np.isfinite(embeddings).all():
        raise ValueError("non-finite embeddings")
    return embeddings


def embed_patches(
    model: torch.nn.Module,
    patches_path: Path,
    batch_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """CLS embedding of every patch, in file order."""
    with h5py.File(patches_path) as f:
        images = f["img"]
        batches = [
            embed_images(model, images[start : start + batch_size], mean, std)
            for start in range(0, len(images), batch_size)
        ]
    return np.concatenate(batches)


def main() -> None:
    data = REPO / "data"
    slides = list(IDC_PATIENTS)
    parser = argparse.ArgumentParser(description="Embed HEST-bench IDC patches.")
    parser.add_argument("--model", choices=list(LOADERS), default="phikon")
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument("--out", type=Path, help="default: processed/MODEL")
    parser.add_argument("--slides", nargs="+", choices=slides, default=slides)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    out = args.out or data / "processed" / args.model

    seed = 0  # inference draws no random numbers; recorded for the manifest
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name, load = LOADERS[args.model]
    model = load(device)
    out.mkdir(parents=True, exist_ok=True)
    for slide_id in args.slides:
        slide = load_slide(args.root, slide_id)
        start = time.perf_counter()
        embeddings = embed_patches(
            model, slide.patches_path, args.batch_size, *NORMALISATION[name]
        )
        rate = len(embeddings) / (time.perf_counter() - start)
        np.savez(
            out / f"{slide_id}.npz",
            embeddings=embeddings,
            barcodes=slide.barcodes.astype(str),
        )
        print(f"{slide_id}: {embeddings.shape} at {rate:.0f} patches/s", flush=True)

    config = {
        "model": name,
        "revision": REVISIONS[name],
        "dtype": str(next(model.parameters()).dtype),
        "normalisation": NORMALISATION[name],
        "slides": args.slides,
        "batch_size": args.batch_size,
        "device": device,
    }
    write_manifest(out, f"embed-{args.model}-idc", config, seed)


if __name__ == "__main__":
    main()
