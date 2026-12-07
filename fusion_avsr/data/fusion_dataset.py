"""Training/evaluation data for the joint model: cached frozen features + live landmark inputs.

One item is one clip:
- ``audio`` ``(T, 1024)`` and ``appearance`` ``(T, 768)``: float16 features
  read from the cache shard (one stored variant of each);
- ``patches`` ``(38, T, 32, 32)`` and ``coords`` ``(38, 2, T)``: landmark
  encoder inputs cut from the shard's raw mp4 + pkl (extracted from
  ``landmark_inputs.tar`` into ``<shard>/landmark_inputs/``);
- ``tokens``: the transcript as SentencePiece ids; ``snr_class``: label of
  the chosen audio variant (0 = clean ... 6 = -5 dB).
Only the requested streams are read, so an audio-only run needs neither the
appearance files nor the landmark tars.

Variant choice: in training, each clip draws one audio and one appearance
variant per epoch, seeded by (seed, epoch, clip), so a resumed run sees the
same draws. In evaluation the variant is fixed (see ``FusionDataset``).

Batches are capped by padded frames (``FrameBudgetBatchSampler``), not by
clip count: the landmark encoder's memory grows with frames, and clip
lengths vary ~5x.
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset, Sampler

from fusion_avsr.data.cache import DEFAULT_SEED, ShardReader, stable_seed
from fusion_avsr.encoders.landmark import pad_landmark_batch, prepare_landmark_inputs
from fusion_avsr.utils.logging import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

STREAMS = ("audio", "appearance", "landmark")
# Clips where fewer frames than this had a real face detection are dropped
# when the landmark stream is used (their landmarks are mostly filled in).
MIN_FACE_FRACTION = 0.5


def face_fraction(landmark_path: PathLike) -> float:
    """Fraction of a clip's frames that have a real (not missing) landmark detection."""
    with open(landmark_path, "rb") as f:
        landmarks = pickle.load(f)
    return sum(lm is not None for lm in landmarks) / max(len(landmarks), 1)


class FusionDataset(Dataset):
    """Clips of one split, from every finished cache shard (or a chosen subset)."""

    def __init__(
        self,
        cache_dir: PathLike,
        split: str,
        streams: Sequence[str],
        tokenizer,
        shards: Optional[Sequence[int]] = None,
        train: bool = True,
        audio_variant: Optional[int] = None,
        appearance_variant: int = 0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """Index the clips.

        Args:
            cache_dir: Cache root containing ``<split>/shard-XXXX/``.
            split: ``"train"``, ``"val"`` or ``"test"``.
            streams: Any of ``"audio"``, ``"appearance"``, ``"landmark"``.
            tokenizer: A ``sentencepiece.SentencePieceProcessor``.
            shards: Shard indices to use; ``None`` = all finished shards.
            train: If True, variants are drawn at random per clip per epoch.
            audio_variant: Evaluation only. Fixed audio variant id; ``None``
                cycles through the stored variants by clip position, so a
                validation pass covers every SNR class.
            appearance_variant: Evaluation only. Fixed appearance variant id.
            seed: Seed for the per-epoch variant draws.

        Raises:
            ValueError: If a stream name is unknown.
            FileNotFoundError: If no finished shard is found.
        """
        unknown = set(streams) - set(STREAMS)
        if unknown:
            raise ValueError(f"unknown streams {sorted(unknown)}; choose from {STREAMS}")
        self.streams = list(streams)
        self.tokenizer = tokenizer
        self.train = train
        self.audio_variant = audio_variant
        self.appearance_variant = appearance_variant
        self.seed = seed
        self.epoch = 0

        shard_dirs = sorted(
            d for d in (Path(cache_dir) / split).glob("shard-*")
            if (d / "DONE").exists() and "-limit" not in d.name
            and (shards is None or int(d.name.split("-")[1]) in set(shards))
        )
        if not shard_dirs:
            raise FileNotFoundError(f"no finished {split} shards in {cache_dir}")
        self.readers = [ShardReader(d) for d in shard_dirs]
        self.items = [(r, i) for r, reader in enumerate(self.readers) for i in range(len(reader))]

        if "landmark" in self.streams:
            kept = [item for item in self.items if face_fraction(self._raw_path(item, ".pkl")) >= MIN_FACE_FRACTION]
            logger.info("%s: dropped %d/%d clips with < %.0f%% face detections",
                        split, len(self.items) - len(kept), len(self.items), 100 * MIN_FACE_FRACTION)
            self.items = kept
        self.lengths = [self.readers[r].clips[i]["T"] for r, i in self.items]
        logger.info("%s: %d clips from %d shards, streams %s", split, len(self.items), len(shard_dirs), self.streams)

    def _raw_path(self, item: tuple, suffix: str) -> Path:
        r, i = item
        reader = self.readers[r]
        return reader.shard_dir / "landmark_inputs" / f"{reader.clips[i]['sample_id']}{suffix}"

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch, which reseeds the training variant draws."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        r, i = self.items[idx]
        reader = self.readers[r]
        clip = reader.clips[i]
        num_audio, num_appearance = len(clip["audio_variants"]), len(clip["appearance_variants"])
        if self.train:
            rng = random.Random(stable_seed(self.seed, self.epoch, r, i))
            a, v = rng.randrange(num_audio), rng.randrange(num_appearance)
        else:
            a = idx % num_audio if self.audio_variant is None else self.audio_variant
            v = self.appearance_variant

        fields = []
        if "audio" in self.streams:
            fields.append(f"audio.v{a}")
        if "appearance" in self.streams:
            fields.append(f"appearance.v{v}")
        arrays = reader.get(i, fields)

        num_frames = clip["T"]
        item: Dict[str, object] = {}
        if "landmark" in self.streams:
            patches, coords = prepare_landmark_inputs(self._raw_path(self.items[idx], ".mp4"),
                                                      self._raw_path(self.items[idx], ".pkl"))
            num_frames = min(num_frames, patches.shape[1])  # the two crops can differ by a frame
            item["patches"], item["coords"] = patches[:, :num_frames], coords[:, :, :num_frames]
        if "audio" in self.streams:
            item["audio"] = torch.tensor(arrays[f"audio.v{a}"][:num_frames])  # copy: the memmap is read-only
        if "appearance" in self.streams:
            item["appearance"] = torch.tensor(arrays[f"appearance.v{v}"][:num_frames])  # copy: the memmap is read-only

        item.update(
            T=num_frames,
            tokens=torch.tensor(self.tokenizer.encode(clip["transcript"]), dtype=torch.long),
            transcript=clip["transcript"],
            sample_id=clip["sample_id"],
            snr_class=clip["audio_variants"][a]["snr_class"],
            audio_variant=a,
            appearance_variant=v,
        )
        return item


def collate_fusion(samples: List[Dict[str, object]]) -> Dict[str, object]:
    """Pad a list of ``FusionDataset`` items into one batch.

    Returns:
        ``lengths`` ``(B,)``; ``audio``/``appearance`` ``(B, T_max, D)``
        float16 (zero-padded); ``patches``/``coords`` as from
        ``pad_landmark_batch``; ``tokens`` ``(B, L_max)`` padded with -1 and
        ``token_lengths`` ``(B,)``; ``snr_class`` ``(B,)``; plus the
        per-clip lists ``transcript``, ``sample_id``, ``audio_variant``,
        ``appearance_variant``.
    """
    lengths = torch.tensor([s["T"] for s in samples], dtype=torch.long)
    max_frames = int(lengths.max())
    batch: Dict[str, object] = {"lengths": lengths}
    for name in ("audio", "appearance"):
        if name in samples[0]:
            padded = torch.zeros(len(samples), max_frames, samples[0][name].shape[1], dtype=samples[0][name].dtype)
            for b, s in enumerate(samples):
                padded[b, :s["T"]] = s[name]
            batch[name] = padded
    if "patches" in samples[0]:
        batch["patches"], batch["coords"], _ = pad_landmark_batch([(s["patches"], s["coords"]) for s in samples])

    token_lengths = torch.tensor([len(s["tokens"]) for s in samples], dtype=torch.long)
    tokens = torch.full((len(samples), max(int(token_lengths.max()), 1)), -1, dtype=torch.long)
    for b, s in enumerate(samples):
        tokens[b, :len(s["tokens"])] = s["tokens"]
    batch.update(
        tokens=tokens,
        token_lengths=token_lengths,
        snr_class=torch.tensor([s["snr_class"] for s in samples], dtype=torch.long),
    )
    for key in ("transcript", "sample_id", "audio_variant", "appearance_variant"):
        batch[key] = [s[key] for s in samples]
    return batch


class FrameBudgetBatchSampler(Sampler):
    """Batches of similar-length clips whose padded size (clips x longest clip) stays under a frame budget.

    The order depends only on (seed, epoch), and ``start_batch`` skips the
    batches already done, so a run resumed mid-epoch continues exactly
    where it stopped.
    """

    def __init__(self, lengths: Sequence[int], max_frames: int, shuffle: bool, seed: int = DEFAULT_SEED) -> None:
        """Args:
            lengths: Frame count of every clip, by dataset index.
            max_frames: Budget for ``len(batch) * max(length in batch)``. A
                single clip longer than the budget gets a batch of its own.
            shuffle: Shuffle clips and batches (training) or keep a fixed
                order (evaluation).
            seed: Base seed for the shuffles.
        """
        self.lengths = list(lengths)
        self.max_frames = max_frames
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Choose the epoch's order and how many of its batches to skip."""
        self.epoch, self.start_batch = epoch, start_batch

    def batches(self) -> List[List[int]]:
        """All of this epoch's batches, as lists of dataset indices."""
        rng = random.Random(stable_seed(self.seed, "batches", self.epoch))
        order = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(order)
        # Sort within large chunks: batches get similar lengths (little padding)
        # while the epoch still mixes short and long clips.
        chunk = 2000
        order = [i for start in range(0, len(order), chunk)
                 for i in sorted(order[start:start + chunk], key=lambda j: self.lengths[j])]

        batches, current, longest = [], [], 0
        for i in order:
            new_longest = max(longest, self.lengths[i])
            if current and new_longest * (len(current) + 1) > self.max_frames:
                batches.append(current)
                current, new_longest = [], self.lengths[i]
            current.append(i)
            longest = new_longest
        if current:
            batches.append(current)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self.batches()[self.start_batch:])

    def __len__(self) -> int:
        return len(self.batches()) - self.start_batch
