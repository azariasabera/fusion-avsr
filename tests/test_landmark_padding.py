"""Padding must not change a sample's outputs (batch-independence of the landmark model)."""

import torch

from fusion_avsr.models.landmark.lrlp import NUM_LRLPS
from fusion_avsr.models.landmark.pretrain import GridWordRecognitionModel


def test_padded_sample_matches_unpadded_sample():
    torch.manual_seed(0)
    model = GridWordRecognitionModel(num_classes=51).eval()
    num_frames, padded_frames = 12, 20

    patches = torch.randn(1, NUM_LRLPS, num_frames, 32, 32)
    coords = torch.randn(1, NUM_LRLPS, 2, num_frames)
    mask = torch.ones(1, num_frames, dtype=torch.bool)

    padded_patches = torch.zeros(1, NUM_LRLPS, padded_frames, 32, 32)
    padded_patches[:, :, :num_frames] = patches
    padded_coords = torch.zeros(1, NUM_LRLPS, 2, padded_frames)
    padded_coords[..., :num_frames] = coords
    padded_mask = torch.zeros(1, padded_frames, dtype=torch.bool)
    padded_mask[:, :num_frames] = True

    with torch.no_grad():
        reference = model(patches, coords, mask)
        padded = model(padded_patches, padded_coords, padded_mask)

    torch.testing.assert_close(padded, reference, atol=1e-5, rtol=1e-5)