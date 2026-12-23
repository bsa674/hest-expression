import io
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from PIL import Image
from pydantic import BaseModel

from hest_expression.embed import LOADERS, NORMALISATION, embed_images
from hest_expression.manifest import REPO

PATCH = 224  # pixels; the models were fitted on patches of 112 um at this size
MAX_BYTES = 1_000_000  # an uncompressed patch is 150 kB


class GenePrediction(BaseModel):
    gene: str
    log1p_count: float
    # Mean over the four held-out patients. None if undefined in any of them.
    held_out_pearson: float | None


class Prediction(BaseModel):
    embedding: str
    genes: list[GenePrediction]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    default = REPO / "data/processed/model-phikon/model.npz"
    with np.load(Path(os.environ.get("MODEL_PATH", default))) as f:
        app.state.fitted = dict(f)
    name, load = LOADERS[str(app.state.fitted["embedding"])]
    app.state.encoder = load("cuda" if torch.cuda.is_available() else "cpu")
    app.state.normalisation = NORMALISATION[name]
    yield


app = FastAPI(
    title="hest-expression",
    description="Predicts expression of 50 genes from an H&E patch of breast cancer. "
    "Research use only. Some genes are predicted poorly: read `held_out_pearson`.",
    lifespan=lifespan,
)


async def read_patch(request: Request) -> np.ndarray:
    """The request body as an RGB array, refusing anything but one patch."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, f"image is larger than {MAX_BYTES} bytes")
    try:
        # Size is read from the header, before any pixels are decoded.
        with Image.open(io.BytesIO(body), formats=["PNG", "JPEG"]) as image:
            if image.size != (PATCH, PATCH) or image.mode != "RGB":
                found = f"{image.size[0]} x {image.size[1]} {image.mode}"
                raise HTTPException(422, f"expected {PATCH} x {PATCH} RGB, got {found}")
            return np.array(image)
    # A header claiming a huge image raises DecompressionBombError, and an empty
    # colour profile IndexError.
    except (
        IndexError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:
        raise HTTPException(422, "body is not a readable PNG or JPEG") from error


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


IMAGE_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            kind: {"schema": {"type": "string", "format": "binary"}}
            for kind in ("image/png", "image/jpeg")
        },
    }
}


@app.post("/predict", openapi_extra=IMAGE_BODY)
def predict(
    request: Request, patch: Annotated[np.ndarray, Depends(read_patch)]
) -> Prediction:
    """Send one 224 x 224 RGB patch covering 112 um as the raw request body."""
    state = request.app.state
    features = embed_images(state.encoder, patch[None], *state.normalisation)
    fitted = state.fitted
    values = (features @ fitted["weights"] + fitted["intercept"])[0]
    values = np.maximum(values, 0)  # ridge can go below zero; a log1p count cannot
    rows = zip(fitted["genes"], values, fitted["held_out_pearson"], strict=True)
    return Prediction(
        embedding=str(fitted["embedding"]),
        genes=[
            GenePrediction(
                gene=str(gene),
                log1p_count=value,
                held_out_pearson=None if math.isnan(pearson) else pearson,
            )
            for gene, value, pearson in rows
        ],
    )
