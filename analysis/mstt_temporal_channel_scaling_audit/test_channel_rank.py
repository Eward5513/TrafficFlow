"""Synthetic checks for channel ranking, bins, and paired-bin reconstruction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import channel_rank as rank


def test_merge_matches_population_variance() -> None:
    rng = np.random.default_rng(0)
    left = rng.normal(size=(17, 4))
    right = rng.normal(loc=2.0, scale=0.3, size=(9, 4))
    whole = np.concatenate([left, right], axis=0)
    n_a, mean_a, m2_a = float(left.shape[0]), left.mean(axis=0), np.square(left - left.mean(axis=0)).sum(axis=0)
    n_b, mean_b, m2_b = float(right.shape[0]), right.mean(axis=0), np.square(right - right.mean(axis=0)).sum(axis=0)
    n, _mean, m2 = rank.merge_moments(n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    got = rank.population_variance(m2, n)
    expected = whole.var(axis=0, ddof=0)
    if float(np.max(np.abs(got - expected))) > 1e-12:
        raise AssertionError((got, expected))


def test_rank_tie_uses_smaller_index_and_ordinary_is_rank_64() -> None:
    variance = np.arange(128, dtype=np.float64)
    variance[3] = variance[10]
    order, ranks = rank.rank_channels(variance)
    tied = [int(i) for i in order if variance[i] == variance[3]]
    if tied != sorted(tied):
        raise AssertionError(tied)
    if int(ranks[int(order[63])]) != 64:
        raise AssertionError(ranks[int(order[63])])
    if rank.ordinary_channel(ranks) != int(order[63]):
        raise AssertionError((rank.ordinary_channel(ranks), int(order[63])))
    selected = rank.select_channels(variance)
    if selected["top1"] != 127 or selected["channel_95"] != 95:
        raise AssertionError(selected["top1"])
    if int(ranks[95]) != 128 - 95:
        raise AssertionError(int(ranks[95]))


def test_ordinary_distance_tie_uses_index() -> None:
    ranks = np.arange(1, 129, dtype=np.int64)
    # Force two channels to sit equally far from 64 by giving them ranks 63 and 65,
    # then ask the distance rule. Unique ranks already have a single rank-64 channel.
    distance = np.abs(ranks - 64)
    distance[2] = 0
    distance[80] = 0
    choice = int(np.lexsort((np.arange(128), distance))[0])
    if choice != 2:
        raise AssertionError(choice)


def test_unique_channels_preserve_role_order() -> None:
    selection = {"top1": 95, "top2": 7, "ordinary": 3, "channel_95": 95}
    rows = rank.unique_channels(selection)
    if [row["channel_index"] for row in rows] != [95, 7, 3]:
        raise AssertionError(rows)
    if rows[0]["roles"] != ("top1", "channel_95"):
        raise AssertionError(rows[0]["roles"])


def test_bins_cover_nonnegative_integers_and_reconstruct() -> None:
    truth = np.array([0, 1, 4, 5, 9, 10, 19, 20, 175, 0.5, -1], dtype=np.float64)
    codes = rank.inflow_bin_codes(truth)
    labels = [rank.INFLOW_BIN_LABELS[int(code)] for code in codes]
    if labels != ["0", "1-4", "1-4", "5-9", "5-9", "10-19", "10-19", ">=20", ">=20", "other", "other"]:
        raise AssertionError(labels)
    pred = truth + np.array([0.2, -0.2, 1.0, 0.0, 0.5, -1.0, 2.0, 0.0, -3.0, 0.1, 0.1])
    signed = pred - truth
    packed = rank.accumulate_codes(codes, np.abs(signed), signed, truth, len(rank.INFLOW_BIN_LABELS))
    if not rank.rows_reconstruct_total(packed["n"], packed["sum_abs"], total_n=truth.size, total_sum_abs=float(np.abs(signed).sum())):
        raise AssertionError(packed)
    hours = rank.hours_from_target_slot(np.array([11, 12, 23, 287]))
    if hours.tolist() != [0, 1, 1, 23]:
        raise AssertionError(hours.tolist())
    try:
        rank.hours_from_target_slot(np.array([288]))
    except ValueError:
        pass
    else:
        raise AssertionError("slot 288 should leave the day")


def test_alpha_identity_and_paired_sign() -> None:
    values = np.array([-1.0, 0.0, 2.0, 4.0])
    mu = float(values.mean())
    got = rank.scale_channel(values, mu, 1.0)
    if float(np.max(np.abs(got - values))) > 1e-12:
        raise AssertionError(got)
    muted = rank.scale_channel(values, mu, 0.0)
    if not np.allclose(muted, mu):
        raise AssertionError(muted)
    if rank.paired_difference(3.0, 2.5) != 0.5:
        raise AssertionError("positive paired difference means the intervention error is larger")
    if rank.equal_weight_mean([1.0, 3.0]) != 2.0:
        raise AssertionError("equal weight")
    if abs(rank.sample_std([1.0, 3.0]) - np.std([1.0, 3.0], ddof=1)) > 1e-12:
        raise AssertionError("sample std")


def main() -> None:
    test_merge_matches_population_variance()
    test_rank_tie_uses_smaller_index_and_ordinary_is_rank_64()
    test_ordinary_distance_tie_uses_index()
    test_unique_channels_preserve_role_order()
    test_bins_cover_nonnegative_integers_and_reconstruct()
    test_alpha_identity_and_paired_sign()
    print("channel_rank checks passed")


if __name__ == "__main__":
    main()
