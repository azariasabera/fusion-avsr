#!/bin/bash
#SBATCH --account=your_project_name
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-31
#SBATCH --output=/scratch/your_project_name/logs/build_cache_%A_%a.log

# Builds one cache shard per array task. Usage:
#   sbatch --array=0-31 slurm/build_cache.sh train                 # ~31k clips -> 32 shards
#   sbatch --array=0    slurm/build_cache.sh val                   # ~1k clips  -> 1 shard
#   sbatch --array=0-1  --time=06:00:00 slurm/build_cache.sh test  # 1315 clips -> 2 shards
# Finished shards are skipped, so resubmitting only redoes missing ones.
#
# --time: a limit=10 smoke run measured 3.46 s/clip for train/val (4 audio +
# 3 appearance variants) -> ~1 h per 1000-clip shard, 2 h with buffer. Test
# stores 25 audio + 5 appearance variants (~15 s/clip estimated), hence the
# --time override above.

SPLIT=${1:?usage: sbatch slurm/build_cache.sh <train|val|test>}

module purge
export PATH="/scratch/your_project_name/environments/fusion-avsr-cpu-env/bin:$PATH"

set -e

python scripts/build_cache.py \
  split="$SPLIT" \
  shard_index="$SLURM_ARRAY_TASK_ID" \
  num_threads="$SLURM_CPUS_PER_TASK" \
  output_dir=/scratch/your_project_name/cache/v1 \
  musan_root=/scratch/your_project_name/datasets/musan_noise/datasets/nhattruongdev/musan-noise/versions/1/musan \
  appearance_checkpoint=/scratch/your_project_name/checkpoints/auto_avsr/vsr_trlrs3vox2_base.pth
