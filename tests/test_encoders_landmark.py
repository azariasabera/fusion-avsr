"""LandmarkEncoder on a few real, whole LRS3 clips: output contract, mask, no NaNs, trainable weights.

Needs the LRS3 trainval manifest, so it only runs on the cluster; elsewhere
it is skipped. Set LANDMARK_CHECKPOINT to a GRID-pretraining
``best_<timestamp>.pth`` to also check that the pretrained weights load.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
import torch

from fusion_avsr.data.paths import MANIFEST_DIR

MANIFEST_PATH = Path(os.environ.get("LRS3_TRAINVAL_MANIFEST", MANIFEST_DIR / "lrs3_trainval_manifest.csv"))
CHECKPOINT_PATH = os.environ.get("LANDMARK_CHECKPOINT")
NUM_CLIPS = 2

pytestmark = pytest.mark.skipif(not MANIFEST_PATH.exists(), reason=f"no LRS3 manifest at {MANIFEST_PATH}")


def test_landmark_encoder_on_real_clips():
    from fusion_avsr.encoders.landmark import LandmarkEncoder, pad_landmark_batch, prepare_landmark_inputs

    rows = pd.read_csv(MANIFEST_PATH).head(NUM_CLIPS)
    samples = [prepare_landmark_inputs(r.video_path, r.landmark_path) for r in rows.itertuples()]
    patches, coords, lengths = pad_landmark_batch(samples)

    encoder = LandmarkEncoder(checkpoint_path=CHECKPOINT_PATH).eval()
    with torch.no_grad():
        out = encoder(patches, coords, lengths)

    assert out.features.shape == (NUM_CLIPS, int(lengths.max()), encoder.output_dim)
    assert out.mask.dtype == torch.bool
    assert out.mask.sum(dim=1).tolist() == lengths.tolist()
    assert torch.isfinite(out.features).all()

    assert not encoder.frozen
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) > 0
    print(f"LandmarkEncoder output_dim={encoder.output_dim} frame_rate_hz={encoder.frame_rate_hz} lengths={lengths.tolist()}")
