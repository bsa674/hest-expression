import json

import h5py
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

from hest_expression.embed import NORMALISATION, embed_patches, normalise
from hest_expression.manifest import write_manifest

MEAN, STD = NORMALISATION["owkin/phikon"]


def test_normalise_scales_each_rgb_channel():
    white = torch.full((1, 2, 2, 3), 255, dtype=torch.uint8)
    out = normalise(white, MEAN, STD)
    assert out.shape == (1, 3, 2, 2)
    expected = (1 - np.array(MEAN)) / np.array(STD)
    np.testing.assert_allclose(out[0, :, 0, 0], expected, rtol=1e-5)


def test_embeddings_keep_file_order_across_batches(tmp_path):
    images = np.random.default_rng(0).integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
    with h5py.File(tmp_path / "p.h5", "w") as f:
        f["img"] = images
    config = ViTConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        image_size=32,
    )
    torch.manual_seed(0)
    model = ViTModel(config, add_pooling_layer=False).eval()
    batched = embed_patches(model, tmp_path / "p.h5", 2, MEAN, STD)
    with torch.inference_mode():
        single = [
            model(normalise(torch.from_numpy(i[None]), MEAN, STD))
            .last_hidden_state[0, 0]
            .numpy()
            for i in images
        ]
    np.testing.assert_allclose(batched, np.stack(single), atol=1e-5)
    # Guards the check above: identical rows would match in any order.
    gaps = np.abs(batched[:, None] - batched[None]).max(-1)
    assert gaps[~np.eye(5, dtype=bool)].min() > 1e-3


def test_manifest_records_commit_and_seed(tmp_path):
    write_manifest(tmp_path, "x", {"a": 1}, seed=7)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["seed"] == 7
    assert len(manifest["git_commit"]) == 40
    assert isinstance(manifest["git_dirty"], bool)
