"""Train one system of the ablation (A, V, B, C or Fusion) on the cache, resumably.

Runs on a GPU (Kaggle/Colab) with the cache pulled to local disk (see
``notebooks/train_fusion.ipynb``); also runs on CPU for a quick check.

Each epoch: train with per-clip random audio/appearance variants and modality
dropout, then validate on the val split (greedy CTC) and log WER and, for the
gated model, the mean gate weight per SNR class -- the headline behaviour
(weight moving from audio to the visual streams as SNR drops) is visible
from the first epochs.

Checkpoints (``<output_dir>/<run_id>/last.pt`` every ``save_every_minutes``
and at the end of every epoch, ``best.pt`` by val WER) hold everything
needed to continue mid-epoch: with ``resume=true`` a restarted session
continues with the next batch. If ``remote_dir`` is set, the run folder is
copied there with rclone after every save, so a killed session loses at
most ``save_every_minutes`` of training.

Examples:

    python scripts/train_fusion.py system=a cache_dir=/content/cache/v1
    python scripts/train_fusion.py system=fusion cache_dir=/content/cache/v1 \\
        model.landmark_checkpoint=/content/checkpoints/best_20261202_180423.pth \\
        remote_dir=allas:fusion-avsr-runs
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import hydra
import jiwer
import sentencepiece as spm
from omegaconf import DictConfig, OmegaConf

# Clip lengths vary from batch to batch, which fragments GPU memory; must be set before CUDA starts.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.data.fusion_dataset import FrameBudgetBatchSampler, FusionDataset, collate_fusion  # noqa: E402
from fusion_avsr.models.fusion_model import NUM_SNR_CLASSES, FusionModel, greedy_ctc_decode  # noqa: E402
from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

SNR_NAMES = ("clean", "20dB", "15dB", "10dB", "5dB", "0dB", "-5dB")


def to_device(batch: dict, device: torch.device) -> dict:
    """Move the batch's tensors to ``device`` (lists stay as they are)."""
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def lr_factor(step: int, total_steps: int, warmup_fraction: float) -> float:
    """Linear warm-up, then cosine decay to 0."""
    warmup = max(1, int(warmup_fraction * total_steps))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(model: FusionModel, loader: DataLoader, tokenizer, device: torch.device, autocast: dict) -> dict:
    """Greedy-CTC WER overall and per SNR class, the mean gate weights per SNR class,
    and the landmark-only WER of the auxiliary CTC head (if it is on)."""
    model.eval()
    refs, hyps, classes, aux_hyps = [], [], [], []
    gate_sum = torch.zeros(NUM_SNR_CLASSES, len(model.streams))
    gate_frames = torch.zeros(NUM_SNR_CLASSES)
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(**autocast):
            out = model.encode(batch)
        for ids in greedy_ctc_decode(out["ctc_logits"], batch["lengths"], model.blank):
            hyps.append(tokenizer.decode(ids))
        if out["aux_ctc_logits"] is not None:
            for ids in greedy_ctc_decode(out["aux_ctc_logits"], batch["lengths"], model.blank):
                aux_hyps.append(tokenizer.decode(ids))
        refs.extend(batch["transcript"])
        classes.extend(batch["snr_class"].tolist())
        if out["gate"] is not None:
            frame_weights = (out["gate"] * out["mask"].unsqueeze(-1)).sum(1).float().cpu()  # (B, S)
            gate_sum.index_add_(0, batch["snr_class"].cpu(), frame_weights)
            gate_frames.index_add_(0, batch["snr_class"].cpu(), batch["lengths"].float().cpu())

    metrics = {"val_wer": jiwer.wer(refs, hyps)}
    if aux_hyps:
        metrics["val_wer_landmark_aux"] = jiwer.wer(refs, aux_hyps)
    for c, name in enumerate(SNR_NAMES):
        pairs = [(r, h) for r, h, k in zip(refs, hyps, classes) if k == c]
        if pairs:
            metrics[f"val_wer_{name}"] = jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])
        if gate_frames[c] > 0:
            for s, stream in enumerate(model.streams):
                metrics[f"gate_{stream}_{name}"] = float(gate_sum[c, s] / gate_frames[c])
    for r, h in list(zip(refs, hyps))[:3]:
        logger.info("  ref: %s\n  hyp: %s", r, h)
    return metrics


def sync(run_dir: Path, remote_dir: str) -> None:
    """Copy the run folder to the remote (rclone); a failure is logged, not fatal."""
    target = f"{remote_dir.rstrip('/')}/{run_dir.name}"
    result = subprocess.run(["rclone", "copy", str(run_dir), target], capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("rclone copy to %s failed: %s", target, result.stderr.strip()[-500:])


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="train_fusion")
def main(cfg: DictConfig) -> None:
    if cfg.cache_dir is None:
        raise ValueError("cache_dir must be set")
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Native bf16 needs compute capability >= 8 (A100, L4); a T4 only emulates it -> fp16 there.
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    use_fp16 = device.type == "cuda" and not use_bf16
    autocast = {"device_type": device.type, "dtype": torch.bfloat16 if use_bf16 else torch.float16,
                "enabled": device.type == "cuda"}
    streams = list(cfg.system.streams)
    logger.info("System %s: streams %s, fusion %s, device %s (%s)", cfg.system.name, streams, cfg.system.fusion,
                device, "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32")

    tokenizer = spm.SentencePieceProcessor(model_file=str(Path(cfg.cache_dir) / "tokenizer" / cfg.tokenizer))
    train_set = FusionDataset(cfg.cache_dir, "train", streams, tokenizer, shards=cfg.train_shards, train=True,
                              seed=cfg.seed)
    val_set = FusionDataset(cfg.cache_dir, "val", streams, tokenizer, train=False, seed=cfg.seed)
    train_sampler = FrameBudgetBatchSampler(train_set.lengths, cfg.system.max_frames, shuffle=True, seed=cfg.seed)
    val_sampler = FrameBudgetBatchSampler(val_set.lengths, cfg.system.max_frames, shuffle=False)
    num_workers = cfg.num_workers if cfg.num_workers is not None else len(os.sched_getaffinity(0))
    loader_args = {"collate_fn": collate_fusion, "num_workers": num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, batch_sampler=train_sampler, **loader_args)
    val_loader = DataLoader(val_set, batch_sampler=val_sampler, **loader_args)

    model = FusionModel(
        streams, cfg.system.fusion, tokenizer.get_piece_size(),
        d_model=cfg.model.d_model, num_heads=cfg.model.num_heads, post_layers=cfg.model.post_layers,
        decoder_layers=cfg.model.decoder_layers, ffn_dim=cfg.model.ffn_dim, dropout=cfg.model.dropout,
        modality_dropout=cfg.model.modality_dropout, landmark_checkpoint=cfg.model.landmark_checkpoint,
        loss_weights=(cfg.loss.ce, cfg.loss.ctc, cfg.loss.snr), label_smoothing=cfg.loss.label_smoothing,
        aux_landmark_ctc=cfg.loss.aux_landmark_ctc,
    ).to(device)
    landmark_params = list(model.landmark_encoder.parameters()) if model.landmark_encoder is not None else []
    landmark_ids = {id(p) for p in landmark_params}
    other_params = [p for p in model.parameters() if id(p) not in landmark_ids]
    groups = [{"params": other_params, "lr": cfg.optim.lr}]
    if landmark_params:
        groups.append({"params": landmark_params, "lr": cfg.optim.landmark_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.optim.weight_decay)
    total_steps = cfg.epochs * len(train_sampler)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, cfg.optim.warmup_fraction))
    scaler = torch.amp.GradScaler(enabled=use_fp16)
    logger.info("%d trainable parameters (%d in the landmark encoder), %d batches per epoch",
                sum(p.numel() for p in model.parameters()), sum(p.numel() for p in landmark_params), len(train_sampler))

    run_dir = Path(cfg.output_dir) / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, start_batch, best_wer = 0, 0, float("inf")
    if cfg.resume and (run_dir / "last.pt").exists():
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, start_batch, best_wer = state["epoch"], state["batch"], state["best_wer"]
        logger.info("Resumed %s at epoch %d, batch %d (best val WER %.3f)", run_dir, start_epoch, start_batch, best_wer)
    else:
        OmegaConf.save(cfg, run_dir / "config.yaml")

    def save(epoch: int, batch: int, name: str = "last.pt") -> None:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "batch": batch, "best_wer": best_wer,
                 "config": OmegaConf.to_container(cfg, resolve=True)}
        torch.save(state, run_dir / f"{name}.tmp")
        os.replace(run_dir / f"{name}.tmp", run_dir / name)  # never leave a half-written checkpoint
        if cfg.remote_dir:
            sync(run_dir, cfg.remote_dir)

    last_save = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        model.freeze_landmark = epoch < cfg.freeze_landmark_epochs
        train_set.set_epoch(epoch)
        train_sampler.set_epoch(epoch, start_batch if epoch == start_epoch else 0)
        logger.info("Epoch %d/%d%s", epoch + 1, cfg.epochs, " (landmark encoder frozen)" if model.freeze_landmark else "")
        started, clips, num_batches = time.time(), 0, len(train_sampler.batches())
        for batch_index, batch in enumerate(train_loader, start=train_sampler.start_batch):
            batch = to_device(batch, device)
            with torch.autocast(**autocast):
                out = model(batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            clips += len(batch["lengths"])

            if (batch_index + 1) % cfg.log_every == 0:
                logger.info("epoch %d batch %d/%d loss %.3f (ce %.3f ctc %.3f snr %.3f aux %.3f) lr %.2e %.1f clips/s",
                            epoch + 1, batch_index + 1, num_batches, out["loss"].item(),
                            out["ce_loss"].item(), out["ctc_loss"].item(), out["snr_loss"].item(),
                            out["aux_ctc_loss"].item(),
                            scheduler.get_last_lr()[0], clips / (time.time() - started))
            if time.time() - last_save > 60 * cfg.save_every_minutes:
                save(epoch, batch_index + 1)
                last_save = time.time()

        metrics = validate(model, val_loader, tokenizer, device, autocast)
        if "appearance" in model.streams and len(model.streams) > 1:
            # Same val set with appearance removed: how well the rest (incl. landmark) copes.
            model.eval_drop = ("appearance",)
            no_app = validate(model, val_loader, tokenizer, device, autocast)
            model.eval_drop = ()
            metrics.update({f"noapp_{k}": v for k, v in no_app.items() if not k.startswith("val_wer_landmark_aux")})
        metrics.update(epoch=epoch + 1, train_minutes=(time.time() - started) / 60)
        logger.info("Epoch %d: %s", epoch + 1, ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        log_path = run_dir / "metrics.csv"
        is_new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(metrics))
            if is_new:
                writer.writeheader()
            writer.writerow(metrics)

        if metrics["val_wer"] < best_wer:
            best_wer = metrics["val_wer"]
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_wer": best_wer,
                        "config": OmegaConf.to_container(cfg, resolve=True)}, run_dir / "best.pt")
            logger.info("New best val WER %.3f", best_wer)
        save(epoch + 1, 0)
        last_save = time.time()
    logger.info("Done. Best val WER %.3f; run folder %s", best_wer, run_dir)


if __name__ == "__main__":
    main()
