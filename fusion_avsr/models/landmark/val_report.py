"""Post-training validation report for GRID word-recognition pretraining.

Diagnostics only -- nothing here affects training. Given a trained
``GridWordRecognitionModel`` and its validation dataset, writes:

- per-speaker accuracy (full 51-way prediction),
- per-word-category accuracy, both over the full vocabulary and restricted
  to the category's own words (with that restricted task's chance level),
- a PNG of the middle frame's 38 LRLP patches for a few random samples.

GRID sentences follow a fixed grammar (command, color, preposition,
letter, digit, adverb), so a model that only recognises which grammar
slot a word fills scores about 19% overall while staying at chance within
each category. The per-category report makes that failure mode visible.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from fusion_avsr.models.landmark.dataset import GridWordSegmentDataset
from fusion_avsr.models.landmark.lrlp import NUM_LRLPS
from fusion_avsr.models.landmark.pretrain import GridWordRecognitionModel
from fusion_avsr.utils.logging import get_logger

logger = get_logger(__name__)

GRID_WORD_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "command": ("bin", "lay", "place", "set"),
    "color": ("blue", "green", "red", "white"),
    "preposition": ("at", "by", "in", "with"),
    "letter": tuple(chr(code) for code in range(ord("a"), ord("z") + 1) if chr(code) != "w"),
    "digit": ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "zero"),
    "adverb": ("again", "now", "please", "soon"),
}
NUM_PATCH_EXAMPLES = 5

CollateFn = Callable[
    [List[Tuple[torch.Tensor, torch.Tensor, int]]],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]


def _word_labels(dataset: GridWordSegmentDataset) -> torch.Tensor:
    """Return the class index of every row in ``dataset.word_segments``, in row order."""
    return torch.tensor(dataset.word_segments["word"].map(dataset.vocabulary).tolist(), dtype=torch.long)


@torch.no_grad()
def _collect_val_logits(
    model: GridWordRecognitionModel,
    dataset: GridWordSegmentDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    collate_fn: CollateFn,
) -> torch.Tensor:
    """Return ``(N, num_classes)`` logits for every row of ``dataset``, in row order."""
    model.eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn,
    )
    chunks = []
    for patches, coords, _labels, mask in loader:
        chunks.append(model(patches.to(device), coords.to(device), mask.to(device)).cpu())
    return torch.cat(chunks, dim=0)


def _per_speaker_report(logits: torch.Tensor, dataset: GridWordSegmentDataset) -> Dict[str, Dict[str, float]]:
    """Accuracy of the full 51-way prediction for each held-out speaker."""
    predictions = logits.argmax(dim=-1)
    labels = _word_labels(dataset)
    speakers = dataset.word_segments["sample_id"].str.split("_", n=1).str[0]

    report: Dict[str, Dict[str, float]] = {}
    for speaker in sorted(speakers.unique()):
        in_speaker = torch.tensor((speakers == speaker).tolist(), dtype=torch.bool)
        report[speaker] = {
            "accuracy": (predictions[in_speaker] == labels[in_speaker]).float().mean().item(),
            "num_word_segments": int(in_speaker.sum()),
        }
    return report


def _per_category_report(logits: torch.Tensor, dataset: GridWordSegmentDataset) -> Dict[str, Dict[str, float]]:
    """Per GRID word category: full-vocabulary accuracy, and accuracy restricted to that category's words.

    The restricted accuracy takes the argmax over only the category's
    logits, so its chance level is ``1 / num_words`` for the category.
    """
    labels = _word_labels(dataset)
    vocabulary = dataset.vocabulary
    categorized_words = {word for words in GRID_WORD_CATEGORIES.values() for word in words}
    uncategorized = sorted(set(vocabulary) - categorized_words)
    if uncategorized:
        logger.warning(
            "Words missing from GRID_WORD_CATEGORIES, excluded from the category report: %s", uncategorized,
        )

    report: Dict[str, Dict[str, float]] = {}
    for category, words in GRID_WORD_CATEGORIES.items():
        class_ids = [vocabulary[word] for word in words if word in vocabulary]
        if not class_ids:
            continue
        class_index = torch.tensor(class_ids, dtype=torch.long)
        in_category = torch.isin(labels, class_index)
        if not bool(in_category.any()):
            continue

        category_logits = logits[in_category]
        category_labels = labels[in_category]
        full_vocabulary_accuracy = (category_logits.argmax(dim=-1) == category_labels).float().mean().item()
        restricted_predictions = class_index[category_logits[:, class_index].argmax(dim=-1)]
        within_category_accuracy = (restricted_predictions == category_labels).float().mean().item()
        report[category] = {
            "accuracy_full_vocabulary": full_vocabulary_accuracy,
            "accuracy_within_category": within_category_accuracy,
            "chance_within_category": 1.0 / len(class_ids),
            "num_words": len(class_ids),
            "num_word_segments": int(in_category.sum()),
        }
    return report


def _save_random_patch_grid(
    dataset: GridWordSegmentDataset,
    output_path: Path,
    num_samples: int,
    seed: int,
) -> None:
    """Save the middle frame's 38 LRLP patches for random samples, one row per sample, and log each label."""
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), k=min(num_samples, len(dataset)))
    fig, axes = plt.subplots(
        len(indices), NUM_LRLPS,
        figsize=(NUM_LRLPS * 0.35, len(indices) * 0.9), squeeze=False,
    )
    for row, index in enumerate(indices):
        patches, _coords, label = dataset[index]
        word = dataset.word_segments.iloc[index]["word"]
        sample_id = dataset.word_segments.iloc[index]["sample_id"]
        middle_frame = patches.shape[1] // 2
        logger.info(
            "Val patch example %d: row=%d sample_id=%s word=%s label=%d",
            row + 1, index, sample_id, word, label,
        )
        for k in range(NUM_LRLPS):
            axes[row, k].imshow(patches[k, middle_frame].numpy(), cmap="gray")
            axes[row, k].set_xticks([])
            axes[row, k].set_yticks([])
        axes[row, 0].set_ylabel(f"{word}\n{sample_id}", rotation=0, ha="right", va="center", fontsize=8)

    fig.suptitle("Val LRLP patches, middle frame (standardized values, not raw pixels)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def write_val_report(
    model: GridWordRecognitionModel,
    val_dataset: GridWordSegmentDataset,
    device: torch.device,
    collate_fn: CollateFn,
    batch_size: int,
    num_workers: int,
    output_dir: Path,
    run_timestamp: str,
    seed: int,
) -> None:
    """Write per-speaker and per-category val accuracy, plus a patch PNG, from the already-loaded model.

    Args:
        model: The trained model, already on ``device`` with the weights to
            report on loaded.
        val_dataset: The validation dataset to evaluate.
        device: Device to run inference on.
        collate_fn: The same collate function used during training (so any
            input ablation applies here too).
        batch_size: Inference batch size.
        num_workers: DataLoader worker count.
        output_dir: Directory the JSON report and PNG are written to.
        run_timestamp: Suffix shared with the run's other output files.
        seed: Seed for choosing which samples appear in the patch PNG.

    Returns:
        None. Writes ``val_report_<run_timestamp>.json`` and
        ``val_patches_<run_timestamp>.png`` into ``output_dir``.
    """
    logits = _collect_val_logits(model, val_dataset, device, batch_size, num_workers, collate_fn)
    per_speaker = _per_speaker_report(logits, val_dataset)
    per_category = _per_category_report(logits, val_dataset)

    for speaker, stats in per_speaker.items():
        logger.info(
            "Val speaker %s: accuracy=%.4f over %d word segments",
            speaker, stats["accuracy"], stats["num_word_segments"],
        )
    for category, stats in per_category.items():
        logger.info(
            "Val category %s: accuracy (full vocabulary)=%.4f, accuracy within category=%.4f "
            "(chance %.4f, %d words) over %d word segments",
            category, stats["accuracy_full_vocabulary"], stats["accuracy_within_category"],
            stats["chance_within_category"], stats["num_words"], stats["num_word_segments"],
        )

    report_path = output_dir / f"val_report_{run_timestamp}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"per_speaker": per_speaker, "per_category": per_category}, f, indent=2)
    logger.info("Wrote val report to %s", report_path)

    patch_grid_path = output_dir / f"val_patches_{run_timestamp}.png"
    _save_random_patch_grid(val_dataset, patch_grid_path, NUM_PATCH_EXAMPLES, seed)
    logger.info("Wrote val patch examples to %s", patch_grid_path)
