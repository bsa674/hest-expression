import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import ViTModel

from hest_expression.data.loader import IDC_PATIENTS, load_slide
from hest_expression.manifest import REPO, write_manifest

MODEL = "owkin/phikon"
REVISION = "057cc0295895c2df3dd7681a89680da6015cbefe"
# ImageNet statistics, as in Owkin's reference code (HistoSSLscaling, ibot_vit.py).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_phikon(device: str) -> ViTModel:
    """Load frozen Phikon, refusing weights that only partly match the model."""
    model, info = ViTModel.from_pretrained(
        MODEL, revision=REVISION, add_pooling_layer=False, output_loading_info=True
    )
    # transformers fills missing weights with random values and only warns.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Phikon weights did not load fully: {info}")
    return model.eval().to(device)


def normalise(images: torch.Tensor) -> torch.Tensor:
    """uint8 N x H x W x RGB to ImageNet-normalised float N x RGB x H x W."""
    mean = torch.tensor(MEAN, device=images.device)
    std = torch.tensor(STD, device=images.device)
    return ((images.float() / 255 - mean) / std).permute(0, 3, 1, 2)


@torch.inference_mode()
def embed_patches(model: ViTModel, patches_path: Path, batch_size: int) -> np.ndarray:
    """CLS embedding of every patch, in file order."""
    batches = []
    with h5py.File(patches_path) as f:
        for start in range(0, len(f["img"]), batch_size):
            images = torch.from_numpy(f["img"][start : start + batch_size])
            pixels = normalise(images.to(model.device))
            batches.append(model(pixels).last_hidden_state[:, 0].cpu().numpy())
    embeddings = np.concatenate(batches)
    if not np.isfinite(embeddings).all():
        raise ValueError(f"non-finite embeddings from {patches_path}")
    return embeddings


def main() -> None:
    data = REPO / "data"
    slides = list(IDC_PATIENTS)
    parser = argparse.ArgumentParser(description="Embed HEST-bench IDC with Phikon.")
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument("--out", type=Path, default=data / "processed/phikon")
    parser.add_argument("--slides", nargs="+", choices=slides, default=slides)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    seed = 0  # inference draws no random numbers; recorded for the manifest
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_phikon(device)
    args.out.mkdir(parents=True, exist_ok=True)
    for slide_id in args.slides:
        slide = load_slide(args.root, slide_id)
        start = time.perf_counter()
        embeddings = embed_patches(model, slide.patches_path, args.batch_size)
        rate = len(embeddings) / (time.perf_counter() - start)
        np.savez(
            args.out / f"{slide_id}.npz",
            embeddings=embeddings,
            barcodes=slide.barcodes.astype(str),
        )
        print(f"{slide_id}: {embeddings.shape} at {rate:.0f} patches/s", flush=True)

    config = {
        "model": MODEL,
        "revision": REVISION,
        "slides": args.slides,
        "batch_size": args.batch_size,
        "device": device,
    }
    write_manifest(args.out, "embed-phikon-idc", config, seed)


if __name__ == "__main__":
    main()
