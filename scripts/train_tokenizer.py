"""Train the SentencePiece tokenizer shared by the CTC head and the decoder.

Trained on the transcripts of the finished **train** cache shards only, and
written next to the cache (``<cache_dir>/tokenizer/``) so it is uploaded to
Allas with it. Also reports CTC feasibility: CTC can only emit a transcript
of L tokens with R adjacent repeats if L + R <= T (video frames); infeasible
clips are listed so the vocabulary size can be raised if there are many.

Example (seconds, CPU):

    python scripts/train_tokenizer.py cache_dir=/scratch/your_project_name/cache/v1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import sentencepiece as spm
from omegaconf import DictConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fusion_avsr.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def load_train_clips(cache_dir: Path) -> list:
    """Every clip entry (sample_id, transcript, T, ...) of the finished train shards."""
    clips = []
    for shard_dir in sorted((cache_dir / "train").glob("shard-*")):
        if (shard_dir / "DONE").exists() and "-limit" not in shard_dir.name:
            with open(shard_dir / "index.json", encoding="utf-8") as f:
                clips.extend(json.load(f)["clips"])
    return clips


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="train_tokenizer")
def main(cfg: DictConfig) -> None:
    if cfg.cache_dir is None:
        raise ValueError("cache_dir must be set")
    cache_dir = Path(cfg.cache_dir)
    clips = load_train_clips(cache_dir)
    if not clips:
        raise FileNotFoundError(f"no finished train shards in {cache_dir}")
    logger.info("Training a %d-token unigram model on %d train transcripts", cfg.vocab_size, len(clips))

    out_dir = cache_dir / "tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"lrs3_unigram{cfg.vocab_size}"
    # Only <unk> is reserved; the CTC blank and the decoder's sos/eos are added by the model.
    # Deterministic: every sentence is used (no sampling), so no seed is needed.
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(clip["transcript"] for clip in clips),
        model_prefix=str(prefix), vocab_size=cfg.vocab_size, model_type="unigram",
        character_coverage=1.0, unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1,
        minloglevel=2,
    )
    tokenizer = spm.SentencePieceProcessor(model_file=f"{prefix}.model")

    infeasible, tokens_per_second = [], []
    for clip in clips:
        ids = tokenizer.encode(clip["transcript"])
        repeats = sum(a == b for a, b in zip(ids, ids[1:]))
        tokens_per_second.append(len(ids) / max(clip["duration_sec"], 1e-6))
        if len(ids) + repeats > clip["T"]:
            infeasible.append(clip["sample_id"])
    logger.info("Wrote %s.model; mean %.1f tokens/s (video is 25 frames/s)",
                prefix, sum(tokens_per_second) / len(tokens_per_second))
    logger.info("CTC-infeasible clips: %d / %d %s", len(infeasible), len(clips), infeasible[:10])


if __name__ == "__main__":
    main()
