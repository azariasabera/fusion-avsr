"""GRID word-recognition pretraining for the landmark encoder (Modules 1-5).

Trains ``fusion_avsr.models.landmark.pretrain.GridWordRecognitionModel``
(LandmarkEncoder + MS-TCN + 51-word classification head) on GRID's
word-level segments, as a warm start before the landmark encoder joins
main LRS3 fusion training (where it is NOT frozen). After pretraining,
only the encoder's weights are meant to carry forward -- this script
saves the full model checkpoint; downstream code should load just its
``model.encoder.state_dict()``.

Configured via Hydra -- see configs/scripts/pretrain_landmark_grid.yaml
for all available fields. Example invocation:

    python scripts/pretrain_landmark_grid.py \\
        grid_root=/scratch/your_project_name/datasets/kaggle_lipnet/.../data \\
        landmarks_root=/scratch/your_project_name/datasets/grid_landmarks \\
        audio_output_dir=/scratch/your_project_name/datasets/grid_audio
"""

from __future__ import annotations

import functools
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.data.manifest_builder import build_grid_manifest, load_or_build_manifest  # noqa: E402
from fusion_avsr.data.paths import MANIFEST_DIR  # noqa: E402
from fusion_avsr.models.landmark.dataset import (  # noqa: E402
    GridWordSegmentDataset,
    collate_word_segments,
)
from fusion_avsr.models.landmark.normalization import load_or_compute_pixel_stats  # noqa: E402
from fusion_avsr.models.landmark.pretrain import GridWordRecognitionModel, evaluate, train_one_epoch  # noqa: E402
from fusion_avsr.models.landmark.val_report import write_val_report  # noqa: E402
from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

VALID_SPLIT_MODES = ("speaker", "clip")
VALID_INPUT_ABLATIONS = ("none", "patches_only", "coords_only")


def _split_manifest_by_clip(
    manifest: pd.DataFrame,
    val_clip_fraction: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a GRID per-clip manifest into train/val at random clip level (leaky diagnostic control).

    Unlike ``_split_manifest_by_speaker``, validation clips come from the
    same speakers as training clips. This is a diagnostic only: comparing
    its val accuracy to the speaker-held-out val accuracy separates
    failure to generalize across speakers from failure to learn at all.

    Args:
        manifest: The per-clip GRID manifest.
        val_clip_fraction: Fraction of clips held out for validation.
        seed: Random seed controlling which clips are held out.

    Returns:
        A tuple ``(train_manifest, val_manifest)``, each a row subset of
        ``manifest``.

    Raises:
        ValueError: If ``val_clip_fraction`` is not strictly between 0 and 1.
    """
    if not 0.0 < val_clip_fraction < 1.0:
        raise ValueError(f"val_clip_fraction must be in (0, 1), got {val_clip_fraction}")

    num_val = max(1, round(val_clip_fraction * len(manifest)))
    rng = random.Random(seed)
    is_val = pd.Series(False, index=manifest.index)
    is_val.iloc[rng.sample(range(len(manifest)), k=num_val)] = True
    train_manifest = manifest[~is_val].reset_index(drop=True)
    val_manifest = manifest[is_val].reset_index(drop=True)
    return train_manifest, val_manifest


def _split_manifest_by_speaker(
    manifest: pd.DataFrame,
    val_speaker_fraction: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a GRID per-clip manifest into train/val, holding out whole SPEAKERS.

    ``sample_id`` is ``<speaker_id>_<clip_id>``. Splitting at the clip
    level would still let val share a speaker's voice/appearance with
    train; holding out entire speakers instead keeps every word segment
    from a held-out speaker's clips entirely on the val side.

    The number of speakers held out is a FRACTION of however many unique
    speakers are actually present (rounded).

    Args:
        manifest: The per-clip GRID manifest (``build_grid_manifest``'s
            output).
        val_speaker_fraction: Fraction of unique speakers to hold out for
            validation (e.g. 0.1 -> ~10%, rounded).
        seed: Random seed controlling which speakers are held out.

    Returns:
        A tuple ``(train_manifest, val_manifest)``, each a row subset of
        ``manifest``.

    Raises:
        ValueError: If fewer than 2 unique speakers remain after
            filtering -- there is nothing meaningful to split (should
            only trigger on a pathologically small ``limit``, e.g. 1).
    """
    speaker_ids = manifest["sample_id"].str.split("_", n=1).str[0]
    unique_speakers = sorted(speaker_ids.unique())

    if len(unique_speakers) < 2:
        message = (
            f"Need at least 2 unique speakers to split train/val, found "
            f"{len(unique_speakers)} -- check that `limit` isn't cutting the dataset "
            f"down to a single speaker."
        )
        logger.error(message)
        raise ValueError(message)

    num_val_speakers = max(1, min(len(unique_speakers) - 1, round(val_speaker_fraction * len(unique_speakers))))

    rng = random.Random(seed)
    rng.shuffle(unique_speakers)
    val_speakers = set(unique_speakers[:num_val_speakers])

    is_val = speaker_ids.isin(val_speakers)
    train_manifest = manifest[~is_val].reset_index(drop=True)
    val_manifest = manifest[is_val].reset_index(drop=True)
    return train_manifest, val_manifest


def _collate_with_input_ablation(
    batch: List[Tuple[torch.Tensor, torch.Tensor, int]],
    input_ablation: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate a batch, then zero out one input branch for diagnostic ablations."""
    patches, coords, labels, mask = collate_word_segments(batch)
    if input_ablation == "patches_only":
        coords = torch.zeros_like(coords)
    elif input_ablation == "coords_only":
        patches = torch.zeros_like(patches)
    return patches, coords, labels, mask


def _plot_training_curves(history: List[Dict[str, float]], output_path: Path) -> None:
    """Plot per-epoch train/val loss and accuracy side by side, saved as one PNG."""
    import matplotlib.pyplot as plt

    epochs = [entry["epoch"] for entry in history]
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(12, 4.5))

    loss_ax.plot(epochs, [entry["train_loss"] for entry in history], label="train")
    loss_ax.plot(epochs, [entry["val_loss"] for entry in history], label="val")
    loss_ax.set_xlabel("epoch")
    loss_ax.set_ylabel("loss")
    loss_ax.set_title("Loss")
    loss_ax.legend()

    acc_ax.plot(epochs, [entry["train_accuracy"] for entry in history], label="train")
    acc_ax.plot(epochs, [entry["val_accuracy"] for entry in history], label="val")
    acc_ax.set_xlabel("epoch")
    acc_ax.set_ylabel("accuracy")
    acc_ax.set_title("Accuracy")
    acc_ax.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="pretrain_landmark_grid")
def main(cfg: DictConfig) -> None:
    if cfg.grid_root is None or cfg.landmarks_root is None or cfg.audio_output_dir is None:
        raise ValueError("grid_root, landmarks_root, and audio_output_dir must all be set")

    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() or "cpu" in cfg.device else "cpu")

    logger.info(
        "Hyperparameters: batch_size=%d learning_rate=%s weight_decay=%s num_epochs=%d "
        "val_speaker_fraction=%s early_stopping_patience=%d seed=%d device=%s",
        cfg.batch_size, cfg.learning_rate, cfg.weight_decay, cfg.num_epochs,
        cfg.val_speaker_fraction, cfg.early_stopping_patience, cfg.seed, device,
    )

    grid_manifest = load_or_build_manifest(
        MANIFEST_DIR / "grid_manifest.csv",
        build_grid_manifest,
        force_rebuild=cfg.force_rebuild_manifest,
        grid_root=cfg.grid_root,
        landmarks_root=cfg.landmarks_root,
        audio_output_dir=cfg.audio_output_dir,
        limit=cfg.limit,
    )

    if cfg.split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {VALID_SPLIT_MODES}, got {cfg.split_mode!r}")
    if cfg.input_ablation not in VALID_INPUT_ABLATIONS:
        raise ValueError(f"input_ablation must be one of {VALID_INPUT_ABLATIONS}, got {cfg.input_ablation!r}")
    logger.info("Split mode: %s, input ablation: %s", cfg.split_mode, cfg.input_ablation)

    if cfg.split_mode == "speaker":
        train_manifest, val_manifest = _split_manifest_by_speaker(grid_manifest, cfg.val_speaker_fraction, cfg.seed)
    else:
        train_manifest, val_manifest = _split_manifest_by_clip(grid_manifest, cfg.val_clip_fraction, cfg.seed)

    pixel_mean, pixel_std = load_or_compute_pixel_stats(
        MANIFEST_DIR / "grid_pixel_stats.json",
        video_paths=train_manifest["video_path"].tolist(),
        frames_per_video=cfg.pixel_stats_frames_per_video,
        seed=cfg.seed,
    )
    logger.info("Using pixel stats (train speakers only): mean=%.4f std=%.4f", pixel_mean, pixel_std)

    train_dataset = GridWordSegmentDataset(
        grid_root=cfg.grid_root,
        grid_manifest=train_manifest,
        pixel_mean=pixel_mean,
        pixel_std=pixel_std,
        limit=cfg.limit,
        force_rebuild_manifests=cfg.force_rebuild_manifest,
        augment=True,
    )
    val_dataset = GridWordSegmentDataset(
        grid_root=cfg.grid_root,
        grid_manifest=val_manifest,
        pixel_mean=pixel_mean,
        pixel_std=pixel_std,
        vocabulary=train_dataset.vocabulary,
        limit=cfg.limit,
        force_rebuild_manifests=cfg.force_rebuild_manifest,
    )
    logger.info("Train: %d word segments, Val: %d word segments", len(train_dataset), len(val_dataset))

    collate_fn = functools.partial(_collate_with_input_ablation, input_ablation=cfg.input_ablation)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
    )

    model = GridWordRecognitionModel(num_classes=len(train_dataset.vocabulary)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_val_accuracy = 0.0
    best_checkpoint_path: Optional[Path] = None
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, desc=f"Epoch {epoch + 1}/{cfg.num_epochs} [train]",
        )
        val_metrics = evaluate(
            model, val_loader, device, desc=f"Epoch {epoch + 1}/{cfg.num_epochs} [val]",
        )
        logger.info(
            "Epoch %d/%d: train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f",
            epoch + 1, cfg.num_epochs,
            train_metrics["loss"], train_metrics["accuracy"],
            val_metrics["loss"], val_metrics["accuracy"],
        )
        scheduler.step(val_metrics["loss"])

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            epochs_without_improvement = 0
            checkpoint_path = checkpoint_dir / f"best_{run_timestamp}.pth"
            best_checkpoint_path = checkpoint_path
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary": train_dataset.vocabulary,
                    "pixel_mean": pixel_mean,
                    "pixel_std": pixel_std,
                    "val_accuracy": best_val_accuracy,
                },
                checkpoint_path,
            )
            logger.info("New best val_acc=%.4f -- saved checkpoint to %s", best_val_accuracy, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                logger.info(
                    "No val-accuracy improvement for %d epoch(s) (early_stopping_patience=%d) -- "
                    "stopping early after epoch %d/%d",
                    epochs_without_improvement, cfg.early_stopping_patience, epoch + 1, cfg.num_epochs,
                )
                break

    history_path = checkpoint_dir / f"history_{run_timestamp}.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("Wrote training history to %s", history_path)

    curves_path = checkpoint_dir / f"training_curves_{run_timestamp}.png"
    _plot_training_curves(history, curves_path)
    logger.info("Wrote training curves to %s", curves_path)

    if not cfg.val_report:
        return
    if best_checkpoint_path is None:
        logger.warning("No best checkpoint was saved; skipping validation report")
        return

    best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    write_val_report(
        model, val_dataset, device, collate_fn,
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        output_dir=checkpoint_dir, run_timestamp=run_timestamp, seed=cfg.seed,
    )


if __name__ == "__main__":
    main()
