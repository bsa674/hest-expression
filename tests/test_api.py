import io
import struct
import zlib

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from hest_expression.api import app
from hest_expression.export_model import linear_form
from hest_expression.models.ridge import fit_ridge


class MeanColour(torch.nn.Module):
    """Stands in for the image model: the embedding is the mean of each channel."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x.mean(dim=(2, 3)) * self.weight


@pytest.fixture
def client():
    app.state.encoder = MeanColour()
    app.state.normalisation = ((0, 0, 0), (1, 1, 1))
    app.state.fitted = {
        "embedding": np.array("phikon"),
        "genes": np.array(["RED", "BLUE"]),
        "weights": np.array([[2.0, 0], [0, 0], [0, 3.0]]),
        "intercept": np.array([0.5, 0]),
        "held_out_pearson": np.array([0.7, np.nan]),
    }
    return TestClient(app)  # not entered, so the real model is never loaded


def encode(size=(224, 224), mode="RGB", colour=(255, 0, 51), kind="PNG"):
    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, kind)
    return buffer.getvalue()


def test_prediction_matches_hand_calculation(client):
    response = client.post("/predict", content=encode())
    assert response.status_code == 200
    red, blue = response.json()["genes"]
    assert red == {"gene": "RED", "log1p_count": 2.5, "held_out_pearson": 0.7}
    assert blue["log1p_count"] == pytest.approx(0.6)
    assert blue["held_out_pearson"] is None


def test_negative_prediction_is_reported_as_zero(client):
    app.state.fitted["intercept"] = np.array([-9.0, 0])
    red, blue = client.post("/predict", content=encode()).json()["genes"]
    assert red["log1p_count"] == 0
    assert blue["log1p_count"] == pytest.approx(0.6)


def forge_size(png, side):
    """A small PNG whose header claims side x side pixels."""
    header = b"IHDR" + struct.pack(">II", side, side) + png[24:29]
    return png[:12] + header + struct.pack(">I", zlib.crc32(header)) + png[33:]


def empty_profile(png):
    """A PNG with an empty colour profile after its pixels."""
    chunk = struct.pack(">I", 0) + b"iCCP" + struct.pack(">I", zlib.crc32(b"iCCP"))
    return png[:-12] + chunk + png[-12:]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"", 422),
        (b"not an image", 422),
        (encode()[:200], 422),
        (encode(size=(512, 512)), 422),
        (encode(mode="L", colour=0), 422),
        (encode(kind="GIF"), 422),
        (forge_size(encode(), 60_000), 422),
        (empty_profile(encode()), 422),
        (b"0" * 1_000_001, 413),
    ],
)
def test_bad_body_is_rejected(client, body, status):
    assert client.post("/predict", content=body).status_code == status


def test_linear_form_matches_the_fitted_pipeline():
    rng = np.random.default_rng(0)
    x = rng.normal(3, [1, 5, 0.1, 2], size=(90, 4))
    y = x @ rng.normal(size=(4, 2)) + 7
    model = fit_ridge(x, y, np.repeat(["P1", "P2", "P3"], 30))
    weights, intercept = linear_form(model)
    np.testing.assert_allclose(x @ weights + intercept, model.predict(x))
