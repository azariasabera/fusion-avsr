"""Build one shard of the frozen-encoder feature cache (audio + appearance, every noise variant).

Run once per shard on CPU (``slurm/build_cache.sh`` runs all shards of a split
as an array job). A shard that already has its ``DONE`` marker is skipped, so
re-running only fills in missing shards. See ``fusion_avsr/data/cache.py`` for
what is stored.

Examples:

    # time a few clips first (writes to a separate "-limit" shard directory)
    python scripts/build_cache.py split=train shard_index=0 limit=10 \\
        output_dir=/scratch/your_project_name/cache/v1 \\
        musan_root=/scratch/.../musan appearance_checkpoint=/path/to/vsr_trlrs3vox2_base.pth

    # one real shard
    python scripts/build_cache.py split=train shard_index=0 output_dir=... musan_root=... appearance_checkpoint=...
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from omegaconf import DictConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.data.cache import (  # noqa: E402
    ShardWriter,
    corrupt_crops,
    plan_appearance_variants,
    plan_audio_variants,
    pool_to_video_rate,
    split_train_val,
    stable_seed,
)
from fusion_avsr.data.noise_augmentation import DEFAULT_HELD_OUT_CATEGORY, NoiseMixer  # noqa: E402
from fusion_avsr.data.paths import MANIFEST_DIR  # noqa: E402
from fusion_avsr.encoders.appearance import AppearanceEncoder, crop_mouth, crops_to_input  # noqa: E402
from fusion_avsr.encoders.audio import AudioEncoder  # noqa: E402
from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

SAMPLE_RATE = 16000


def load_split(cfg: DictConfig) -> pd.DataFrame:
    """Return the clips of ``cfg.split``, sorted by sample_id, without clips that have no landmarks."""
    if cfg.split == "test":
        manifest = pd.read_csv(cfg.test_manifest or MANIFEST_DIR / "lrs3_test_manifest.csv")
        manifest = manifest.sort_values("sample_id").reset_index(drop=True)
    else:
        trainval = pd.read_csv(cfg.trainval_manifest or MANIFEST_DIR / "lrs3_trainval_manifest.csv")
        train, val = split_train_val(trainval, cfg.val_fraction, cfg.seed)
        manifest = train if cfg.split == "train" else val
    has_landmarks = manifest["landmark_path"].fillna("") != ""
    if (~has_landmarks).any():
        logger.warning("Dropping %d %s clips with no landmark file", int((~has_landmarks).sum()), cfg.split)
    return manifest[has_landmarks].reset_index(drop=True)


@torch.inference_mode()
def encode_clip(
    row: pd.Series,
    clip_index: int,
    cfg: DictConfig,
    audio_encoder: AudioEncoder,
    appearance_encoder: AppearanceEncoder,
    mixer: NoiseMixer,
) -> tuple:
    """Compute every stored field of one clip.

    Returns:
        ``(fields, info)``: field name -> ``(T, D)`` float16 array, and the
        clip's index entry.
    """
    crops = crop_mouth(row.video_path, row.landmark_path).numpy()  # (T, 96, 96, 3) uint8
    num_frames = len(crops)
    waveform, sample_rate = sf.read(row.audio_path, dtype="float32")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate}")

    audio_plan = plan_audio_variants(cfg.split, clip_index, cfg.num_noisy_audio, cfg.seed)
    appearance_plan = plan_appearance_variants(cfg.split, clip_index, cfg.num_corrupted_appearance, cfg.seed)

    fields = {}
    for variant in audio_plan:
        mixed = waveform if variant["category"] is None else mixer.mix(waveform, variant["snr_db"], variant["category"])
        out = audio_encoder(torch.from_numpy(mixed)[None], torch.tensor([len(mixed)]))
        fields[f"audio.v{variant['k']}"] = pool_to_video_rate(out.features[0].numpy(), num_frames).astype(np.float16)

    for variant in appearance_plan:
        corrupted = corrupt_crops(crops, variant["kind"], variant["severity"], variant["seed"])
        video = crops_to_input(torch.from_numpy(corrupted))[None]  # (1, T, 1, 88, 88)
        out = appearance_encoder(video, torch.tensor([num_frames]))
        fields[f"appearance.v{variant['k']}"] = out.features[0].numpy().astype(np.float16)

    for name, array in fields.items():
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite values in {name} (after float16 cast)")

    info = {
        "sample_id": row.sample_id,
        "transcript": row.transcript,
        "duration_sec": float(row.duration_sec),
        "video_path": row.video_path,
        "landmark_path": row.landmark_path,
        "audio_variants": audio_plan,
        "appearance_variants": appearance_plan,
    }
    return fields, info


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="build_cache")
def main(cfg: DictConfig) -> None:
    if cfg.split not in ("train", "val", "test"):
        raise ValueError(f"split must be train, val or test, got {cfg.split!r}")
    if cfg.output_dir is None or cfg.musan_root is None or cfg.appearance_checkpoint is None:
        raise ValueError("output_dir, musan_root and appearance_checkpoint must be set")
    if cfg.num_threads:
        torch.set_num_threads(cfg.num_threads)

    clips = load_split(cfg)
    num_shards = math.ceil(len(clips) / cfg.shard_size)
    if cfg.shard_index >= num_shards:
        logger.info("%s has %d clips = %d shards; shard %d does not exist, nothing to do",
                    cfg.split, len(clips), num_shards, cfg.shard_index)
        return

    shard_name = f"shard-{cfg.shard_index:04d}" + (f"-limit{cfg.limit}" if cfg.limit else "")
    shard_dir = Path(cfg.output_dir) / cfg.split / shard_name
    if (shard_dir / "DONE").exists():
        logger.info("%s already done, skipping", shard_dir)
        return

    start = cfg.shard_index * cfg.shard_size
    shard_clips = clips.iloc[start:start + cfg.shard_size]
    if cfg.limit:
        shard_clips = shard_clips.head(cfg.limit)
    logger.info("%s: %d clips -> %s (%d shards in this split)", cfg.split, len(shard_clips), shard_dir, num_shards)

    audio_encoder = AudioEncoder()
    appearance_encoder = AppearanceEncoder(cfg.appearance_checkpoint)
    mixer = NoiseMixer(
        cfg.musan_root,
        held_out_category=None if cfg.split == "test" else DEFAULT_HELD_OUT_CATEGORY,
        seed=stable_seed(cfg.seed, cfg.split, cfg.shard_index, "noise"),
    )

    writer = ShardWriter(shard_dir)
    skipped = []
    started = time.time()
    for n, (clip_index, row) in enumerate(shard_clips.iterrows(), start=1):
        try:
            fields, info = encode_clip(row, clip_index, cfg, audio_encoder, appearance_encoder, mixer)
        except (ValueError, OverflowError, RuntimeError, OSError) as error:
            logger.warning("Skipping %s: %s", row.sample_id, error)
            skipped.append({"sample_id": row.sample_id, "reason": str(error)})
            continue
        writer.add_clip(fields, info)
        if n % 25 == 0 or n == len(shard_clips):
            elapsed = time.time() - started
            logger.info("%d/%d clips, %.2f s/clip, ~%.0f min left",
                        n, len(shard_clips), elapsed / n, elapsed / n * (len(shard_clips) - n) / 60)
    writer.close(skipped)


if __name__ == "__main__":
    main()
