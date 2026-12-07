"""Pack each cache shard's raw videos and landmark files into one tar, for shipping to Colab.

The landmark encoder is trainable, so its inputs (raw mp4 + ``.pkl``
landmarks) travel to Colab instead of cached features; patches are cut in
the DataLoader with ``prepare_landmark_inputs``. To avoid uploading ~60k
loose files, every finished cache shard gets one uncompressed tar holding
exactly its clips (mp4s are already compressed):

    <cache_dir>/<split>/shard-0000/landmark_inputs.tar
        <sample_id>.mp4
        <sample_id>.pkl

On Colab the tar is extracted to ``<shard>/landmark_inputs/`` next to the
cached features. Shards without ``DONE`` and ``-limitN`` test shards are
ignored; shards that already have a tar are skipped, so re-running is safe.

Example (I/O only, a few minutes; run on a compute node, not the login node):

    srun --account=your_project_name --partition=small --time=01:00:00 --mem=4G \\
        python scripts/pack_landmark_inputs.py cache_dir=/scratch/your_project_name/cache/v1 split=train
"""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import hydra
from omegaconf import DictConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

TAR_NAME = "landmark_inputs.tar"


def pack_shard(shard_dir: Path) -> None:
    """Write ``shard_dir/landmark_inputs.tar`` with every clip's mp4 and pkl, named by sample_id."""
    with open(shard_dir / "index.json", encoding="utf-8") as f:
        clips = json.load(f)["clips"]

    tmp_path = shard_dir / (TAR_NAME + ".tmp")
    with tarfile.open(tmp_path, "w") as tar:
        for clip in clips:
            tar.add(clip["video_path"], arcname=f"{clip['sample_id']}.mp4")
            tar.add(clip["landmark_path"], arcname=f"{clip['sample_id']}.pkl")
    tmp_path.rename(shard_dir / TAR_NAME)  # only a complete tar gets the final name
    size_mb = (shard_dir / TAR_NAME).stat().st_size / 1e6
    logger.info("%s: %d clips, %.0f MB", shard_dir / TAR_NAME, len(clips), size_mb)


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="pack_landmark_inputs")
def main(cfg: DictConfig) -> None:
    if cfg.cache_dir is None:
        raise ValueError("cache_dir must be set")
    shard_dirs = sorted(
        d for d in (Path(cfg.cache_dir) / cfg.split).glob("shard-*")
        if (d / "DONE").exists() and "-limit" not in d.name
    )
    logger.info("%d finished %s shards in %s", len(shard_dirs), cfg.split, cfg.cache_dir)
    for shard_dir in shard_dirs:
        if (shard_dir / TAR_NAME).exists():
            logger.info("%s already packed, skipping", shard_dir.name)
            continue
        pack_shard(shard_dir)


if __name__ == "__main__":
    main()
