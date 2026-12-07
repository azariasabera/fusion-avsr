"""Colab smoke test: is cutting landmark patches in the DataLoader fast enough to feed the GPU?

Trains the landmark encoder (warm start, dummy loss, mixed precision) for a
fixed number of steps on real clips and measures how much of each step the
GPU spends waiting for the next batch. Each clip is read the way training
will read it: cached audio/appearance features from the shard (memory-mapped)
plus landmark patches cut from the raw mp4 + pkl with ``prepare_landmark_inputs``.

Decision rule: data-wait fraction under ~10-15 % -> keep raw mp4 + pkl;
above -> the CPU side is the bottleneck and the input format must change.

Expects the shards to be pulled and their ``landmark_inputs.tar`` extracted
to ``<shard>/landmark_inputs/`` (``notebooks/colab_smoke.ipynb`` does that).

Example:

    python scripts/colab_smoke.py cache_dir=/content/cache/v1 shards=[0] \\
        landmark_checkpoint=/content/checkpoints/best_20261202_180423.pth
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import hydra

# Clip lengths vary from batch to batch, which fragments GPU memory; must be set before CUDA starts.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.data.cache import ShardReader  # noqa: E402
from fusion_avsr.encoders.landmark import LandmarkEncoder, pad_landmark_batch, prepare_landmark_inputs  # noqa: E402
from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

CACHED_FIELDS = ("audio.v0", "appearance.v0")


class ShardClips(Dataset):
    """One shard's clips: cached features (read but unused here) + landmark inputs cut from raw mp4 + pkl."""

    def __init__(self, shard_dir: Path) -> None:
        self.reader = ShardReader(shard_dir)
        self.raw_dir = shard_dir / "landmark_inputs"

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self.reader.get(i, CACHED_FIELDS)  # same disk reads as training, result not needed
        sample_id = self.reader.clips[i]["sample_id"]
        return prepare_landmark_inputs(self.raw_dir / f"{sample_id}.mp4", self.raw_dir / f"{sample_id}.pkl")


def collate(samples: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, ...]:
    return pad_landmark_batch(samples)


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="colab_smoke")
def main(cfg: DictConfig) -> None:
    if cfg.cache_dir is None:
        raise ValueError("cache_dir must be set")
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU: the data-wait fraction is only meaningful on the real Colab GPU")
    torch.manual_seed(cfg.seed)

    cpu_count = len(os.sched_getaffinity(0))
    num_workers = cfg.num_workers if cfg.num_workers is not None else cpu_count
    # Native bf16 needs compute capability >= 8 (A100, L4); a T4 only emulates it, which is slow -> fp16 there.
    use_bf16 = torch.cuda.get_device_capability()[0] >= 8
    logger.info("GPU %s | CPU cores (nproc) %d | DataLoader workers %d | %s autocast",
                torch.cuda.get_device_name(0), cpu_count, num_workers, "bf16" if use_bf16 else "fp16")

    dataset = ConcatDataset([ShardClips(Path(cfg.cache_dir) / cfg.split / f"shard-{s:04d}") for s in cfg.shards])
    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate,
        pin_memory=True, drop_last=True, generator=torch.Generator().manual_seed(cfg.seed),
    )
    if len(loader) < cfg.steps:
        raise ValueError(f"only {len(loader)} batches for {cfg.steps} steps; add shards or lower steps")

    device = torch.device("cuda")
    model = LandmarkEncoder(cfg.landmark_checkpoint).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(enabled=not use_bf16)
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    wait_s = compute_s = 0.0
    losses = []
    step_end = time.perf_counter()
    for step, (patches, coords, lengths) in enumerate(loader):
        if step == cfg.steps:
            break
        batch_ready = time.perf_counter()

        patches, coords = patches.to(device, non_blocking=True), coords.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            out = model(patches, coords, lengths)
            loss = out.features[out.mask].float().pow(2).mean()  # dummy loss, only to drive backward
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()

        step_end_new = time.perf_counter()
        if step >= cfg.warmup_steps:  # worker start-up is not steady state
            wait_s += batch_ready - step_end
            compute_s += step_end_new - batch_ready
        step_end = step_end_new
        losses.append(loss.item())
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        if (step + 1) % 10 == 0:
            logger.info("step %d/%d loss %.4f", step + 1, cfg.steps, loss.item())

    measured = cfg.steps - cfg.warmup_steps
    wait_fraction = wait_s / (wait_s + compute_s)
    logger.info("---- results (%d steps after %d warm-up, batch %d) ----", measured, cfg.warmup_steps, cfg.batch_size)
    logger.info("GPU %s, nproc %d, workers %d", torch.cuda.get_device_name(0), cpu_count, num_workers)
    logger.info("data wait %.3f s/step, GPU compute %.3f s/step", wait_s / measured, compute_s / measured)
    logger.info("data-wait fraction %.1f %% (keep raw mp4 + pkl if under %.0f %%)",
                100 * wait_fraction, 100 * cfg.max_wait_fraction)
    logger.info("throughput %.1f clips/s, peak GPU memory %.2f GB",
                measured * cfg.batch_size / (wait_s + compute_s), torch.cuda.max_memory_allocated() / 1e9)
    logger.info("loss first %.4f -> last %.4f", losses[0], losses[-1])
    logger.info("VERDICT: %s", "data loading keeps up" if wait_fraction < cfg.max_wait_fraction
                else "GPU is waiting on the CPU -- rethink the landmark input format")


if __name__ == "__main__":
    main()
