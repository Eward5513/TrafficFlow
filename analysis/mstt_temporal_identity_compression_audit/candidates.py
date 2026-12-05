"""Candidate library of one identity table, split into independent groups so they run in parallel."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from analysis.mstt_temporal_identity_compression_audit import (
    clustering,
    fourier,
    joint_basis,
    low_rank,
    spline,
    ssa,
    wavelet,
)
from analysis.mstt_temporal_identity_compression_audit.candidate_core import Candidate, table_only

DAY = 288
SHUFFLE_SEEDS = (42, 43, 44)
GROUPS = ("controls", "fourier", "spline", "wavelet", "lowrank", "joint", "ssa", "cluster")


def control_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length, dim = table.shape
    out = [
        table_only("original", "control", "Original", {}, table, role="control", n_float=int(table.size), deployable=True,
                   overhead="the trained table itself"),
        table_only("zero", "control", "Zero", {}, np.zeros_like(table), role="control", n_float=0, deployable=False),
        table_only("global_mean", "control", "Global mean row", {}, np.tile(table.mean(axis=0), (length, 1)), role="control",
                   n_float=dim, deployable=True, overhead="one D-vector"),
    ]
    for seed in SHUFFLE_SEEDS:
        permutation = np.random.default_rng(seed).permutation(length)
        candidate = table_only(f"shuffle|seed={seed}", "control", f"Row shuffle seed {seed}", {"seed": seed}, table[permutation],
                               role="control", n_float=int(table.size), deployable=False,
                               overhead="same rows in a random time order; destroys temporal order only")
        candidate.meta["permutation_sha"] = int(np.random.default_rng(seed).permutation(length)[:8].sum())
        out.append(candidate)
    if kind == "tid":
        out.extend(component_interventions(table))
    return out


def component_interventions(table: np.ndarray) -> list[Candidate]:
    """TID main-effect decomposition tables: mu, A (TOD), B (DOW), C (interaction) combinations."""
    cube = np.asarray(table, dtype=np.float64).reshape(7, DAY, -1)
    mu = cube.mean(axis=(0, 1))
    a = cube.mean(axis=0) - mu
    b = cube.mean(axis=1) - mu
    c = cube - mu - a[None] - b[:, None]
    parts = {"mu": np.broadcast_to(mu, cube.shape), "A": np.broadcast_to(a[None], cube.shape),
             "B": np.broadcast_to(b[:, None], cube.shape), "C": c}
    recipes = {
        "only_mu": ("mu",), "mu_A": ("mu", "A"), "mu_B": ("mu", "B"), "mu_A_B": ("mu", "A", "B"), "mu_A_C": ("mu", "A", "C"),
        "remove_A": ("mu", "B", "C"), "remove_B": ("mu", "A", "C"), "remove_C": ("mu", "A", "B"),
    }
    out = []
    for name, use in recipes.items():
        total = sum(parts[item] for item in use)
        out.append(table_only(f"component|{name}", "component_intervention", f"components {name}", {"keep": list(use)},
                              np.asarray(total).reshape(7 * DAY, -1), role="intervention", n_float=None,
                              overhead="main-effect probe; remove_B equals mu_A_C and remove_C equals mu_A_B as tables"))
    return out


def build_group(group: str, kind: str, table: np.ndarray, ctx: dict[str, Any]) -> tuple[list[Candidate], list[dict[str, str]]]:
    skipped: list[dict[str, str]] = []
    if group == "controls":
        return control_candidates(kind, table), skipped
    if group == "fourier":
        out = []
        for function in (fourier.lowfreq_candidates, fourier.topenergy_candidates, fourier.daily_candidates,
                         fourier.dailyweekly_candidates, fourier.daytype_candidates, fourier.dct_candidates):
            out.extend(function(kind, table))
        out.extend(fourier.band_interventions(kind, table))
        return out, skipped
    if group == "spline":
        out = list(spline.bspline_candidates(kind, table))
        out.extend(fourier.daytype_candidates(kind, table, in_day="bspline"))
        out.extend(spline.daily_lowrank_candidates(kind, table))
        out.extend(spline.pla_candidates(kind, table))
        return out, skipped
    if group == "wavelet":
        return wavelet.haar_candidates(kind, table), list(wavelet.SKIPPED)
    if group == "lowrank":
        return low_rank.pca_candidates(kind, table) + low_rank.pca_interventions(kind, table), skipped
    if group == "joint":
        out = joint_basis.fourier_pca_candidates(kind, table)
        out.extend(joint_basis.fourier_first_candidates(kind, table))
        out.extend(joint_basis.bspline_pca_candidates(kind, table))
        return out, skipped
    if group == "ssa":
        return ssa.ssa_candidates(kind, table), skipped
    if group == "cluster":
        return clustering.cluster_candidates(kind, table, ctx["train_flow"]), skipped
    raise ValueError(group)
