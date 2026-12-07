"""Feature cache: shard write/read round-trip, 50->25 Hz length rule, even spread of noise conditions."""

from collections import Counter

import numpy as np

from fusion_avsr.data.cache import ShardReader, ShardWriter, plan_audio_variants, pool_to_video_rate


def test_shard_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    clips = [rng.standard_normal((t, 4)).astype(np.float16) for t in (5, 3, 7)]
    writer = ShardWriter(tmp_path)
    for i, array in enumerate(clips):
        writer.add_clip({"audio.v0": array, "appearance.v0": array * 2}, {"sample_id": f"clip{i}"})
    writer.close()

    reader = ShardReader(tmp_path)
    assert len(reader) == 3
    for i, array in enumerate(clips):
        out = reader.get(i, ["audio.v0", "appearance.v0"])
        np.testing.assert_array_equal(out["audio.v0"], array)
        np.testing.assert_array_equal(out["appearance.v0"], array * 2)


def test_pooled_audio_matches_video_length():
    for num_audio_frames in (168, 169, 170, 171, 172):  # around 2 x 85, odd and even
        pooled = pool_to_video_rate(np.ones((num_audio_frames, 8), dtype=np.float32), num_frames=85)
        assert pooled.shape == (85, 8)


def test_train_noise_conditions_are_evenly_spread():
    cells = Counter()
    for clip_index in range(180):
        for variant in plan_audio_variants("train", clip_index, num_noisy=3)[1:]:
            cells[(variant["category"], variant["snr_db"])] += 1
    assert len(cells) == 18  # 3 seen categories x 6 SNRs, held-out "noise" never used
    assert set(cells.values()) == {30}
    assert len(plan_audio_variants("test", 0, num_noisy=3)) == 25
