"""AudioEncoder on a few real LRS3 clips: output contract, exact mask lengths, frozen weights, no NaNs.

Needs the LRS3 trainval manifest (with extracted .wav files) and the
wav2vec2 weights, so it only runs on the cluster; elsewhere it is skipped.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
import soundfile as sf
import torch

from fusion_avsr.data.paths import MANIFEST_DIR

MANIFEST_PATH = Path(os.environ.get("LRS3_TRAINVAL_MANIFEST", MANIFEST_DIR / "lrs3_trainval_manifest.csv"))
NUM_CLIPS = 3

pytestmark = pytest.mark.skipif(not MANIFEST_PATH.exists(), reason=f"no LRS3 manifest at {MANIFEST_PATH}")


def _expected_num_frames(num_samples: int, kernels, strides) -> int:
    """Valid frame count after wav2vec2's conv stack, computed independently of the model."""
    for kernel, stride in zip(kernels, strides):
        num_samples = (num_samples - kernel) // stride + 1
    return num_samples


@pytest.fixture(scope="module")
def encoder():
    from fusion_avsr.encoders.audio import AudioEncoder
    return AudioEncoder()


@pytest.fixture(scope="module")
def batch():
    rows = pd.read_csv(MANIFEST_PATH).head(NUM_CLIPS)
    waveforms = [torch.from_numpy(sf.read(path, dtype="float32")[0]) for path in rows["audio_path"]]
    lengths = torch.tensor([len(w) for w in waveforms])
    padded = torch.zeros(len(waveforms), int(lengths.max()))
    for i, w in enumerate(waveforms):
        padded[i, :len(w)] = w
    return padded, lengths


def test_output_contract_and_exact_mask(encoder, batch):
    waveforms, lengths = batch
    out = encoder(waveforms, lengths)

    assert out.features.shape[:2] == out.mask.shape
    assert out.features.shape[0] == len(lengths)
    assert out.features.shape[2] == encoder.output_dim
    assert out.mask.dtype == torch.bool

    config = encoder.model.config
    expected = [_expected_num_frames(int(n), config.conv_kernel, config.conv_stride) for n in lengths]
    assert out.mask.sum(dim=1).tolist() == expected
    assert out.features.shape[1] == max(expected)

    assert torch.isfinite(out.features).all()
    print(f"AudioEncoder output_dim={encoder.output_dim} frame_rate_hz={encoder.frame_rate_hz}")


def test_padding_does_not_change_features(encoder, batch):
    waveforms, lengths = batch
    shortest = int(lengths.argmin())
    alone = encoder(waveforms[shortest:shortest + 1, :lengths[shortest]], lengths[shortest:shortest + 1])
    batched = encoder(waveforms, lengths)

    num_frames = int(alone.mask.sum())
    torch.testing.assert_close(
        batched.features[shortest, :num_frames], alone.features[0, :num_frames], atol=1e-3, rtol=1e-3,
    )


def test_encoder_is_frozen(encoder):
    assert encoder.frozen
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0
    encoder.train()
    assert not encoder.training  # a frozen encoder stays in eval mode
