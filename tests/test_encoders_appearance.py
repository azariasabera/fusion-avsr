"""AppearanceEncoder on a few real LRS3 clips: crop shape, output contract, mask, no NaNs, frozen weights.

Needs the LRS3 trainval manifest and an auto-AVSR VSR checkpoint (set
APPEARANCE_CHECKPOINT to its path), so it only runs on the cluster;
elsewhere it is skipped.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
import torch

from fusion_avsr.data.paths import MANIFEST_DIR

MANIFEST_PATH = Path(os.environ.get("LRS3_TRAINVAL_MANIFEST", MANIFEST_DIR / "lrs3_trainval_manifest.csv"))
CHECKPOINT_PATH = os.environ.get("APPEARANCE_CHECKPOINT")
NUM_CLIPS = 2

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.exists() or CHECKPOINT_PATH is None,
    reason="needs the LRS3 manifest and APPEARANCE_CHECKPOINT",
)


def test_appearance_encoder_on_real_clips():
    from fusion_avsr.encoders.appearance import AppearanceEncoder, pad_appearance_batch, prepare_appearance_inputs

    rows = pd.read_csv(MANIFEST_PATH).head(NUM_CLIPS)
    samples = [prepare_appearance_inputs(r.video_path, r.landmark_path) for r in rows.itertuples()]
    assert all(s.shape[1:] == (1, 88, 88) for s in samples)
    video, lengths = pad_appearance_batch(samples)

    encoder = AppearanceEncoder(CHECKPOINT_PATH)
    out = encoder(video, lengths)

    assert out.features.shape == (NUM_CLIPS, int(lengths.max()), encoder.output_dim)
    assert out.mask.dtype == torch.bool
    assert out.mask.sum(dim=1).tolist() == lengths.tolist()
    assert torch.isfinite(out.features).all()

    assert encoder.frozen
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0
    encoder.train()
    assert not encoder.training  # a frozen encoder stays in eval mode
    print(f"AppearanceEncoder output_dim={encoder.output_dim} frame_rate_hz={encoder.frame_rate_hz} lengths={lengths.tolist()}")
