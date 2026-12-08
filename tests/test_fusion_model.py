"""Joint model and batch sampler: synthetic data, CPU."""

from __future__ import annotations

import torch

from fusion_avsr.data.fusion_dataset import FrameBudgetBatchSampler
from fusion_avsr.models.fusion_model import FusionModel, greedy_ctc_decode

VOCAB = 20


def make_batch(streams, lengths=(8, 6), num_tokens=(3, 2)) -> dict:
    """A random padded batch shaped like ``collate_fusion``'s output."""
    batch_size, max_frames = len(lengths), max(lengths)
    batch = {"lengths": torch.tensor(lengths), "snr_class": torch.tensor([0, 5][:batch_size])}
    if "audio" in streams:
        batch["audio"] = torch.randn(batch_size, max_frames, 1024).half()
    if "appearance" in streams:
        batch["appearance"] = torch.randn(batch_size, max_frames, 768).half()
    if "landmark" in streams:
        batch["patches"] = torch.randn(batch_size, 38, max_frames, 32, 32)
        batch["coords"] = torch.randn(batch_size, 38, 2, max_frames)
    tokens = torch.full((batch_size, max(num_tokens)), -1)
    for b, n in enumerate(num_tokens):
        tokens[b, :n] = torch.randint(VOCAB, (n,))
    batch.update(tokens=tokens, token_lengths=torch.tensor(num_tokens))
    return batch


def test_gated_fusion_trains_a_step_and_gate_ignores_dropped_streams():
    streams = ["audio", "appearance", "landmark"]
    model = FusionModel(streams, "gated", VOCAB, d_model=32, num_heads=2, post_layers=1, decoder_layers=1, ffn_dim=64,
                        aux_landmark_ctc=0.3)
    out = model(make_batch(streams))
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["aux_ctc_loss"]) and out["aux_ctc_loss"] > 0
    out["loss"].backward()

    # Dropout 1.0 drops all but one random stream per clip: that stream must get all the weight.
    model.drop_probs = [1.0, 1.0, 1.0]
    gate = model.encode(make_batch(streams))["gate"]
    assert torch.allclose(gate.sum(-1), torch.ones(gate.shape[:2]))
    assert ((gate == 0) | (gate == 1)).all()


def test_audio_only_and_concat_systems_run():
    for streams, fusion in ((["audio"], "concat"), (["audio", "appearance"], "concat")):
        model = FusionModel(streams, fusion, VOCAB, d_model=32, num_heads=2, post_layers=1, decoder_layers=1, ffn_dim=64)
        batch = make_batch(streams)
        out = model(batch)
        assert torch.isfinite(out["loss"]) and out["gate"] is None
        assert out["ctc_logits"].shape == (2, 8, VOCAB + 1)
        hypotheses = greedy_ctc_decode(out["ctc_logits"], batch["lengths"], model.blank)
        assert len(hypotheses) == 2 and all(0 <= t < VOCAB for h in hypotheses for t in h)


def test_frame_budget_sampler_respects_budget_and_resumes():
    lengths = [int(x) for x in torch.randint(20, 160, (500,))]
    sampler = FrameBudgetBatchSampler(lengths, max_frames=600, shuffle=True)
    sampler.set_epoch(3)
    batches = sampler.batches()
    assert sorted(i for b in batches for i in b) == list(range(500))
    assert all(len(b) * max(lengths[i] for i in b) <= 600 for b in batches)

    sampler.set_epoch(3, start_batch=10)
    assert list(sampler) == batches[10:]
