"""Orthonormal Haar DWT along time.

PyWavelets is not installed in this environment, so only Haar is implemented here and db4 and
sym4 are recorded as skipped with that reason. Both table lengths (288 = 9 * 2^5 and
2016 = 63 * 2^5) halve exactly five times, so no padding or boundary extension is needed: the
transform is exactly invertible and orthonormal on the unmodified table.

Coefficient layout along time: ``[a_J, d_J, d_{J-1}, ..., d_1]``.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    index_bits_bytes,
)

LEVELS = 5
TOPK_BUDGETS = (64, 128, 256, 512, 1024, 2048)
MULTISCALE_FRACTIONS = (0.25, 0.5)
SKIPPED = [
    {"method": "DWT db4", "reason": "PyWavelets is not installed in this environment; no trusted db4 filter bank available"},
    {"method": "DWT sym4", "reason": "PyWavelets is not installed in this environment; no trusted sym4 filter bank available"},
]
_SQRT2 = np.sqrt(2.0)


def haar_forward(table: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    approx = np.asarray(table, dtype=np.float64)
    details = []
    for _ in range(levels):
        if approx.shape[0] % 2:
            raise ValueError("Haar level needs an even length")
        even, odd = approx[0::2], approx[1::2]
        details.append((even - odd) / _SQRT2)
        approx = (even + odd) / _SQRT2
    return np.concatenate([approx] + details[::-1], axis=0)


def level_slices(length: int, levels: int = LEVELS) -> list[tuple[str, slice]]:
    out = []
    cursor = length // (2 ** levels)
    out.append((f"a{levels}", slice(0, cursor)))
    for level in range(levels, 0, -1):
        size = length // (2 ** level)
        out.append((f"d{level}", slice(cursor, cursor + size)))
        cursor += size
    return out


def haar_inverse(coefs: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    length = coefs.shape[0]
    cursor = length // (2 ** levels)
    approx = coefs[:cursor]
    for level in range(levels, 0, -1):
        size = length // (2 ** level)
        detail = coefs[cursor:cursor + size]
        cursor += size
        out = np.empty((2 * size, coefs.shape[1]))
        out[0::2] = (approx + detail) / _SQRT2
        out[1::2] = (approx - detail) / _SQRT2
        approx = out
    return approx


def rebuild_haar(coef: dict[str, np.ndarray], recipe: dict) -> np.ndarray:
    length, dim, levels = int(recipe["length"]), int(recipe["dim"]), int(recipe["levels"])
    flat = np.zeros(length * dim, dtype=np.float64)
    flat[coef["flat_index"].astype(np.int64)] = coef["values"].astype(np.float64)
    return haar_inverse(flat.reshape(length, dim), levels).astype(np.float32)


def _candidate(cid: str, family: str, method: str, sig: dict, table: np.ndarray, flat_index: np.ndarray,
               values: np.ndarray, *, count_index: bool) -> Candidate:
    length, dim = table.shape
    recipe = {"kind": "haar", "length": int(length), "dim": int(dim), "levels": LEVELS}
    coef = {"flat_index": flat_index.astype(np.int32), "values": values.astype(np.float32)}
    recon = rebuild_haar(coef, recipe)
    total = int(length * dim)
    n_index = int(flat_index.size) if count_index else 0
    return Candidate(
        cid=cid, family=family, method=method, sig=sig, table=recon, n_float=int(flat_index.size), n_index=n_index,
        index_bytes=index_bits_bytes(n_index, total) if count_index else 0,
        overhead="sparse coefficient positions counted as indices" if count_index else "dense coarse block; positions implicit",
        meta={"levels": LEVELS, "wavelet": "haar", "boundary": "none needed; length halves exactly five times"},
        recipe=recipe, coef=coef,
    )


def haar_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length, dim = table.shape
    coefs = haar_forward(table)
    flat = coefs.reshape(-1)
    slices = level_slices(length)
    out = []
    for keep_level in range(1, LEVELS + 1):
        # Approximation at depth keep_level: a_J plus every detail of depth J..keep_level+1... i.e. details deeper than keep_level.
        # Level numbering: d_l halves l times. Keep d_l for l > keep_level, plus a_J. Drop d_l for l <= keep_level.
        mask = np.zeros_like(coefs, dtype=bool)
        for name, piece in slices:
            if name.startswith("a") or int(name[1:]) > keep_level:
                mask[piece] = True
        idx = np.flatnonzero(mask.reshape(-1))
        out.append(_candidate(f"haar_approx|J={keep_level}", "haar_approx", "Haar approximation",
                              {"J": keep_level}, table, idx, flat[idx], count_index=False))
    order = np.lexsort((np.arange(flat.size), -np.abs(flat)))
    for budget in TOPK_BUDGETS:
        if budget >= flat.size:
            continue
        idx = np.sort(order[:budget])
        out.append(_candidate(f"haar_topk|B={budget}", "haar_topk", "Haar top-energy coefficients",
                              {"B": budget}, table, idx, flat[idx], count_index=True))
    for fraction in MULTISCALE_FRACTIONS:
        chosen = []
        for name, piece in slices:
            block = coefs[piece]
            size = block.shape[0] * dim
            start = piece.start * dim
            if name.startswith("a"):
                chosen.append(np.arange(start, start + size))
                continue
            keep = max(1, int(round(fraction * size)))
            magnitude = np.abs(block).reshape(-1)
            local = np.lexsort((np.arange(size), -magnitude))[:keep]
            chosen.append(start + np.sort(local))
        idx = np.concatenate(chosen)
        out.append(_candidate(f"haar_multiscale|q={fraction}", "haar_multiscale", "Haar multiscale details",
                              {"q": fraction}, table, idx, flat[idx], count_index=True))
    return out
