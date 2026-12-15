"""Comprehensive Step 3 & Step 4 evaluation on BOTH Real PIC (N=50) and Synthetic LCD (N=450).

Using an independent 450-sample thin-stroke synthetic benchmark alongside the
50-sample real PIC hardware dataset guards against overfitting to W01's 50 samples
and verifies that every preprocessing & multi-scale improvement generalizes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.ndimage import zoom
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from pic_sim import (
    INK_SIZE,
    REPO_ROOT,
    img_prepare_margin,
    mlp_scores,
    predict_multiscale,
    rotate_180,
    score_gap,
    unpack_bitmap_bytes,
)

DATASET_PATH = REPO_ROOT / "dataset" / "handwritten_data.jsonl"


def load_real_dataset() -> list[tuple[int, np.ndarray, dict]]:
    records = []
    with DATASET_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                grid = unpack_bitmap_bytes(bytes.fromhex(rec["bitmap_hex"]))
                records.append((rec["label"], grid, rec))
    return records


def _zhang_suen_thin(img: np.ndarray) -> np.ndarray:
    im = img.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p2 = im[:-2, 1:-1]
            p3 = im[:-2, 2:]
            p4 = im[1:-1, 2:]
            p5 = im[2:, 2:]
            p6 = im[2:, 1:-1]
            p7 = im[2:, :-2]
            p8 = im[1:-1, :-2]
            p9 = im[:-2, :-2]
            p1 = im[1:-1, 1:-1]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m = (p1 == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                m = (p1 == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if m.any():
                im[1:-1, 1:-1][m] = 0
                changed = True
        if not changed:
            break
    return im


def build_synthetic_lcd_dataset(seed: int = 42) -> list[tuple[int, np.ndarray]]:
    """Render the 450 held-out sklearn digits test images as ~2px thin 64x64 LCD bitmaps."""
    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0
    y = digits.target
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(len(X_te)):
        im8 = X_te[i].reshape(8, 8)
        span = int(rng.integers(20, 48))
        up = zoom(im8, span / 8.0, order=1)
        bw = (up >= 0.45).astype(np.uint8)
        bw_p = np.pad(bw, 2, mode="constant")
        sk = _zhang_suen_thin(bw_p)
        thick = sk.copy()
        thick[1:, :] |= sk[:-1, :]
        thick[:, 1:] |= sk[:, :-1]
        ys, xs = np.nonzero(thick)
        if xs.size == 0:
            thick = bw_p
            ys, xs = np.nonzero(thick)
        crop = thick[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        ch, cw = crop.shape
        grid = np.zeros((64, 64), dtype=np.uint8)
        oy = int(rng.integers(2, max(3, 62 - ch)))
        ox = int(rng.integers(8, max(9, 56 - cw)))
        grid[oy : oy + ch, ox : ox + cw] = crop
        out.append((int(y_te[i]), grid[::-1, ::-1].copy()))
    return out


# ---------------------------------------------------------------------------
# Fast vectorized exact integer fractional area resampling (bit-exact with C!)
# ---------------------------------------------------------------------------
def dilate_grid(grid: np.ndarray, mode: str, span: int) -> np.ndarray:
    if mode == "none":
        return grid
    g = grid.astype(bool)

    def shift(arr, dy, dx):
        out = np.zeros_like(arr)
        sy0, sy1 = max(0, -dy), min(64, 64 - dy)
        sx0, sx1 = max(0, -dx), min(64, 64 - dx)
        out[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = arr[sy0:sy1, sx0:sx1]
        return out

    def cross1(a):
        return a | shift(a, -1, 0) | shift(a, 1, 0) | shift(a, 0, -1) | shift(a, 0, 1)

    def box1(a):
        res = np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                res |= shift(a, dy, dx)
        return res

    def oct2(a):
        res = np.zeros_like(a)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if abs(dx) + abs(dy) <= 3:
                    res |= shift(a, dy, dx)
        return res

    if mode == "cross1":
        return cross1(g).astype(np.uint8)
    if mode == "box1":
        return box1(g).astype(np.uint8)
    if mode == "oct2":
        return oct2(g).astype(np.uint8)
    if mode == "adaptive_mild":
        if span < 18:
            return g.astype(np.uint8)
        elif span < 30:
            return cross1(g).astype(np.uint8)
        else:
            return box1(g).astype(np.uint8)
    if mode == "adaptive":
        if span < 20:
            return g.astype(np.uint8)
        elif span < 36:
            return box1(g).astype(np.uint8)
        else:
            return oct2(g).astype(np.uint8)
    raise ValueError(mode)


def resample_exact_int_fast(
    grid: np.ndarray,
    left8: int,
    top8: int,
    side_x: int,
    side_y: int,
) -> np.ndarray:
    """Bit-exact integer 8x sub-pixel fractional area resampling (vectorized in NumPy)."""
    area = side_x * side_y
    if area <= 0:
        return np.zeros(64, dtype=np.uint8)
    sx = np.arange(64, dtype=np.int32)
    sy = np.arange(64, dtype=np.int32)

    gx = np.arange(8, dtype=np.int32)[:, None]  # (8, 1)
    x0_8 = left8 + gx * side_x
    x1_8 = x0_8 + side_x
    # Overlap matrix Wx: (8, 64), entries in 0..8
    wx = np.maximum(0, np.minimum((sx[None, :] + 1) * 8, x1_8) - np.maximum(sx[None, :] * 8, x0_8))

    gy = np.arange(8, dtype=np.int32)[:, None]
    y0_8 = top8 + gy * side_y
    y1_8 = y0_8 + side_y
    wy = np.maximum(0, np.minimum((sy[None, :] + 1) * 8, y1_8) - np.maximum(sy[None, :] * 8, y0_8))

    # acc[gy, gx] = sum_{sy, sx} wy[gy, sy] * grid[sy, sx] * wx[gx, sx]
    acc = (wy @ grid.astype(np.int32)) @ wx.T
    out = (acc * 16 + (area // 2)) // area
    return np.minimum(16, out).astype(np.uint8).reshape(64)


def gray_post(img: np.ndarray, mode: str) -> np.ndarray:
    arr = img.astype(np.int32)
    if mode == "raw":
        return arr.astype(np.uint8)
    if mode == "max_norm":
        m = int(arr.max())
        return np.minimum(16, (arr * 16 + m // 2) // m).astype(np.uint8) if m else arr.astype(np.uint8)
    if mode == "gain_1.5":
        return np.minimum(16, (arr * 3 + 1) // 2).astype(np.uint8)
    if mode == "gain_2.0":
        return np.minimum(16, arr * 2).astype(np.uint8)
    if mode == "gamma_0.75":
        lut = np.array([int(round(16.0 * ((v / 16.0) ** 0.75))) for v in range(17)], dtype=np.uint8)
        return lut[arr]
    if mode == "smooth_cross":
        # 5-tap binomial filter: (4*c + u + d + l + r + 4) >> 3
        g8 = arr.reshape(8, 8)
        p = np.pad(g8, 1, mode="constant")
        sm = (4 * p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4) >> 3
        return sm.reshape(64).astype(np.uint8)
    if mode == "smooth_cross_max":
        sm = gray_post(img, "smooth_cross").astype(np.int32)
        m = int(sm.max())
        return np.minimum(16, (sm * 16 + m // 2) // m).astype(np.uint8) if m else sm.astype(np.uint8)
    if mode == "smooth_cross_gain15":
        sm = gray_post(img, "smooth_cross").astype(np.int32)
        return np.minimum(16, (sm * 3 + 1) // 2).astype(np.uint8)
    if mode == "smooth_gauss":
        # 3x3 binomial Gaussian filter: [1,2,1; 2,4,2; 1,2,1] / 16 (>> 4)
        g8 = arr.reshape(8, 8)
        p = np.pad(g8, 1, mode="constant")
        sm = (
            4 * p[1:-1, 1:-1]
            + 2 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
            + 8
        ) >> 4
        return sm.reshape(64).astype(np.uint8)
    if mode == "smooth_gauss_max":
        sm = gray_post(img, "smooth_gauss").astype(np.int32)
        m = int(sm.max())
        return np.minimum(16, (sm * 16 + m // 2) // m).astype(np.uint8) if m else sm.astype(np.uint8)
    raise ValueError(mode)


def prep_image(
    grid_raw: np.ndarray,
    *,
    dilation: str = "none",
    margin_num: int = 1,
    margin_den: int = 16,
    center: str = "bbox",
    gray: str = "raw",
    pic_cell8: bool = False,
) -> np.ndarray:
    ys0, xs0 = np.nonzero(grid_raw)
    if xs0.size == 0:
        return np.zeros(64, dtype=np.uint8)
    orig_span = max(int(xs0.max() - xs0.min() + 1), int(ys0.max() - ys0.min() + 1))

    g = dilate_grid(grid_raw, dilation, orig_span)
    if pic_cell8:
        divisor = 0 if margin_num == 0 else margin_den // margin_num
        _, raw8 = img_prepare_margin(g, divisor)
        return gray_post(rotate_180(raw8), gray)

    ys, xs = np.nonzero(g)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    w = xmax - xmin + 1
    h = ymax - ymin + 1
    span = max(w, h)
    margin = 0 if margin_num == 0 else (span * margin_num + margin_den - 1) // margin_den
    side = span + 2 * margin

    bbox_left8 = 4 * (xmin + xmax + 1) - 4 * side
    bbox_top8 = 4 * (ymin + ymax + 1) - 4 * side

    if center == "bbox":
        left8, top8 = bbox_left8, bbox_top8
    elif center == "com_x_clamped":
        n = int(xs.size)
        cx8 = (int(xs.sum()) * 8 + 4 * n + n // 2) // n
        com_l = cx8 - 4 * side
        min_l, max_l = 8 * (xmax + 1) - 8 * side, 8 * xmin
        left8 = min(max(com_l, min_l), max_l) if min_l <= max_l else bbox_left8
        top8 = bbox_top8
    elif center == "com_xy_clamped":
        n = int(xs.size)
        cx8 = (int(xs.sum()) * 8 + 4 * n + n // 2) // n
        cy8 = (int(ys.sum()) * 8 + 4 * n + n // 2) // n
        com_l, com_t = cx8 - 4 * side, cy8 - 4 * side
        min_l, max_l = 8 * (xmax + 1) - 8 * side, 8 * xmin
        min_t, max_t = 8 * (ymax + 1) - 8 * side, 8 * ymin
        left8 = min(max(com_l, min_l), max_l) if min_l <= max_l else bbox_left8
        top8 = min(max(com_t, min_t), max_t) if min_t <= max_t else bbox_top8
    else:
        raise ValueError(center)

    raw8 = resample_exact_int_fast(g, left8, top8, side, side)
    return gray_post(rotate_180(raw8), gray)


# ---------------------------------------------------------------------------
# Multi-scale fusion strategies (all integer-friendly except softmax upper bound)
# ---------------------------------------------------------------------------
def fuse_scores(mode_scores: np.ndarray, strategy: str, weights: Sequence[int] | None = None) -> int:
    """mode_scores: shape (M, 10) int32."""
    M = mode_scores.shape[0]
    preds = [int(np.argmax(mode_scores[m])) for m in range(M)]
    gaps = [score_gap(mode_scores[m], preds[m]) for m in range(M)]

    if strategy == "max_gap":
        best_m = int(np.argmax(gaps))
        return preds[best_m]

    if strategy == "score_sum":
        return int(np.argmax(mode_scores.sum(axis=0)))

    if strategy == "score_weighted":
        w = np.array(weights if weights is not None else list(range(1, M + 1)), dtype=np.int64)
        return int(np.argmax((mode_scores.astype(np.int64) * w[:, None]).sum(axis=0)))

    if strategy == "score_gap_weighted":
        # Weight each mode's score vector by its gap (shifted down to avoid int32 overflow on PIC)
        w = np.maximum(1, np.array(gaps, dtype=np.int64) >> 4)
        return int(np.argmax((mode_scores.astype(np.int64) * w[:, None]).sum(axis=0)))

    if strategy == "score_norm_sum":
        # Scale each mode's scores into [0, 1024] using integer range normalization
        acc = np.zeros(10, dtype=np.int64)
        for m in range(M):
            s = mode_scores[m].astype(np.int64)
            s_min, s_max = int(s.min()), int(s.max())
            span = max(1, s_max - s_min)
            acc += ((s - s_min) * 1024) // span
        return int(np.argmax(acc))

    if strategy == "score_max_pool":
        # For each class, take its best score across scales
        return int(np.argmax(mode_scores.max(axis=0)))

    if strategy == "softmax_avg":
        # Float reference upper bound (calibrated temperature T = 1000)
        acc = np.zeros(10, dtype=np.float64)
        for m in range(M):
            s = mode_scores[m].astype(np.float64) / 1000.0
            s -= s.max()
            p = np.exp(s)
            acc += p / p.sum()
        return int(np.argmax(acc))

    if strategy == "majority_vote_gap":
        counts = np.bincount(preds, minlength=10)
        max_c = int(counts.max())
        cands = [c for c in range(10) if counts[c] == max_c]
        if len(cands) == 1:
            return cands[0]
        # Tie-break by max gap among modes voting for tied candidates
        best_c, best_g = cands[0], -1
        for m in range(M):
            if preds[m] in cands and gaps[m] > best_g:
                best_g = gaps[m]
                best_c = preds[m]
        return best_c

    if strategy == "majority_vote_sum":
        counts = np.bincount(preds, minlength=10)
        max_c = int(counts.max())
        cands = [c for c in range(10) if counts[c] == max_c]
        if len(cands) == 1:
            return cands[0]
        total = mode_scores.sum(axis=0)
        return max(cands, key=lambda c: int(total[c]))

    if strategy == "gap_weighted_vote":
        votes = np.zeros(10, dtype=np.int64)
        for m in range(M):
            votes[preds[m]] += max(1, gaps[m])
        return int(np.argmax(votes))

    if strategy == "borda_top3":
        pts = np.zeros(10, dtype=np.int64)
        for m in range(M):
            order = np.argsort(mode_scores[m])[::-1]
            pts[order[0]] += 3
            pts[order[1]] += 2
            pts[order[2]] += 1
        return int(np.argmax(pts))

    raise ValueError(strategy)


def eval_single_dual(real_data, synth_data, name: str, **prep_kw) -> tuple[int, int]:
    r_ok = sum(mlp_scores(prep_image(g, **prep_kw))[0] == lbl for lbl, g, _ in real_data)
    s_ok = sum(mlp_scores(prep_image(g, **prep_kw))[0] == lbl for lbl, g in synth_data)
    print(f"  {name:48s} | Real: {r_ok:2d}/50 ({r_ok*2:5.1f}%) | Synth: {s_ok:3d}/450 ({s_ok/4.5:5.1f}%)")
    return r_ok, s_ok


def eval_multiscale_dual(real_data, synth_data, label: str, mode_configs: list[dict], strategies: Sequence[str]):
    print(f"\n=== Multi-scale Pack: {label} ===")
    real_scores = []
    for lbl, g, _ in real_data:
        ms = np.stack([mlp_scores(prep_image(g, **cfg))[1] for cfg in mode_configs], axis=0)
        real_scores.append((lbl, ms))
    synth_scores = []
    for lbl, g in synth_data:
        ms = np.stack([mlp_scores(prep_image(g, **cfg))[1] for cfg in mode_configs], axis=0)
        synth_scores.append((lbl, ms))

    # Print individual modes
    for m_idx in range(len(mode_configs)):
        r_ok = sum(int(np.argmax(ms[m_idx])) == lbl for lbl, ms in real_scores)
        s_ok = sum(int(np.argmax(ms[m_idx])) == lbl for lbl, ms in synth_scores)
        print(f"  [Single Mode {m_idx}] {str(mode_configs[m_idx]):42s} | Real: {r_ok:2d}/50 ({r_ok*2:5.1f}%) | Synth: {s_ok:3d}/450 ({s_ok/4.5:5.1f}%)")

    # Oracle upper bound (at least one mode correct)
    r_or = sum(any(int(np.argmax(ms[m])) == lbl for m in range(len(mode_configs))) for lbl, ms in real_scores)
    s_or = sum(any(int(np.argmax(ms[m])) == lbl for m in range(len(mode_configs))) for lbl, ms in synth_scores)
    print(f"  [Oracle (any mode correct)] {'':30s} | Real: {r_or:2d}/50 ({r_or*2:5.1f}%) | Synth: {s_or:3d}/450 ({s_or/4.5:5.1f}%)")

    for st in strategies:
        r_ok = sum(fuse_scores(ms, st) == lbl for lbl, ms in real_scores)
        s_ok = sum(fuse_scores(ms, st) == lbl for lbl, ms in synth_scores)
        print(f"  Strategy: {st:24s} {'':22s} | Real: {r_ok:2d}/50 ({r_ok*2:5.1f}%) | Synth: {s_ok:3d}/450 ({s_ok/4.5:5.1f}%)")


def main() -> None:
    real_data = load_real_dataset()
    synth_data = build_synthetic_lcd_dataset()

    print("=== PART 1: Single-Scale Preprocessing Dual Benchmark (Real N=50 + Synth N=450) ===")
    single_configs = [
        ("PIC baseline div=8  (cell*8)", dict(pic_cell8=True, margin_num=1, margin_den=8)),
        ("PIC baseline div=16 (cell*8)", dict(pic_cell8=True, margin_num=1, margin_den=16)),
        ("PIC baseline div=0  (cell*8)", dict(pic_cell8=True, margin_num=0, margin_den=16)),
        ("Exact m=0    raw", dict(margin_num=0, margin_den=16, dilation="none", gray="raw")),
        ("Exact m=1/16 raw", dict(margin_num=1, margin_den=16, dilation="none", gray="raw")),
        ("Exact m=1/8  raw", dict(margin_num=1, margin_den=8, dilation="none", gray="raw")),
        ("Exact m=1/16 gamma_0.75", dict(margin_num=1, margin_den=16, dilation="none", gray="gamma_0.75")),
        ("Exact m=3/32 gamma_0.75", dict(margin_num=3, margin_den=32, dilation="none", gray="gamma_0.75")),
        ("Exact m=1/8  gamma_0.75", dict(margin_num=1, margin_den=8, dilation="none", gray="gamma_0.75")),
        ("Exact m=1/16 max_norm", dict(margin_num=1, margin_den=16, dilation="none", gray="max_norm")),
        ("Exact m=1/16 smooth_cross", dict(margin_num=1, margin_den=16, dilation="none", gray="smooth_cross")),
        ("Exact m=1/16 smooth_cross_max", dict(margin_num=1, margin_den=16, dilation="none", gray="smooth_cross_max")),
        ("Exact m=1/16 cross1 raw", dict(margin_num=1, margin_den=16, dilation="cross1", gray="raw")),
        ("Exact m=1/16 cross1 max_norm", dict(margin_num=1, margin_den=16, dilation="cross1", gray="max_norm")),
        ("Exact m=1/16 cross1 smooth_cross", dict(margin_num=1, margin_den=16, dilation="cross1", gray="smooth_cross")),
        ("Exact m=1/16 cross1 smooth_cross_max", dict(margin_num=1, margin_den=16, dilation="cross1", gray="smooth_cross_max")),
        ("Exact m=1/16 box1 raw", dict(margin_num=1, margin_den=16, dilation="box1", gray="raw")),
        ("Exact m=1/16 box1 max_norm", dict(margin_num=1, margin_den=16, dilation="box1", gray="max_norm")),
        ("Exact m=1/16 box1 smooth_cross", dict(margin_num=1, margin_den=16, dilation="box1", gray="smooth_cross")),
        ("Exact m=1/16 box1 smooth_cross_max", dict(margin_num=1, margin_den=16, dilation="box1", gray="smooth_cross_max")),
        ("Exact m=1/16 box1 smooth_gauss", dict(margin_num=1, margin_den=16, dilation="box1", gray="smooth_gauss")),
        ("Exact m=1/16 adaptive_mild raw", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="raw")),
        ("Exact m=1/16 adaptive_mild smooth_cross", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross")),
        ("Exact m=1/16 adaptive_mild smooth_cross_max", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross_max")),
        ("Exact m=1/16 adaptive_mild smooth_cross_gain15", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross_gain15")),
        ("Exact m=1/16 adaptive raw", dict(margin_num=1, margin_den=16, dilation="adaptive", gray="raw")),
        ("Exact m=1/16 adaptive max_norm", dict(margin_num=1, margin_den=16, dilation="adaptive", gray="max_norm")),
        ("Exact m=1/16 adaptive smooth_cross", dict(margin_num=1, margin_den=16, dilation="adaptive", gray="smooth_cross")),
        ("Exact m=0    box1 raw", dict(margin_num=0, margin_den=16, dilation="box1", gray="raw")),
        ("Exact m=0    box1 max_norm", dict(margin_num=0, margin_den=16, dilation="box1", gray="max_norm")),
        ("Exact m=0    adaptive raw", dict(margin_num=0, margin_den=16, dilation="adaptive", gray="raw")),
        ("Exact m=0    adaptive smooth_cross", dict(margin_num=0, margin_den=16, dilation="adaptive", gray="smooth_cross")),
        ("Exact m=1/32 adaptive_mild smooth_cross", dict(margin_num=1, margin_den=32, dilation="adaptive_mild", gray="smooth_cross")),
        ("Exact m=1/16 adaptive_mild com_x smooth_cross", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", center="com_x_clamped", gray="smooth_cross")),
        ("Exact m=1/16 adaptive_mild com_xy smooth_cross", dict(margin_num=1, margin_den=16, dilation="adaptive_mild", center="com_xy_clamped", gray="smooth_cross")),
    ]
    for name, kw in single_configs:
        eval_single_dual(real_data, synth_data, name, **kw)

    strategies = [
        "max_gap",
        "score_sum",
        "score_weighted",
        "score_gap_weighted",
        "score_norm_sum",
        "score_max_pool",
        "softmax_avg",
        "majority_vote_gap",
        "majority_vote_sum",
        "gap_weighted_vote",
        "borda_top3",
    ]

    # PART 2A: Pure Step 4 on ORIGINAL PIC 3 modes
    eval_multiscale_dual(
        real_data,
        synth_data,
        "A. Original PIC Preprocessing (div=8, 16, 0)",
        [
            dict(pic_cell8=True, margin_num=1, margin_den=8),
            dict(pic_cell8=True, margin_num=1, margin_den=16),
            dict(pic_cell8=True, margin_num=0, margin_den=16),
        ],
        strategies,
    )

    # PART 2B: Exact Resampling + gamma_0.75 (NO dilation, ultra-simple) across 3 margins
    eval_multiscale_dual(
        real_data,
        synth_data,
        "B. Exact + gamma_0.75 (m=1/16, 3/32, 1/8)",
        [
            dict(margin_num=1, margin_den=16, dilation="none", gray="gamma_0.75"),
            dict(margin_num=3, margin_den=32, dilation="none", gray="gamma_0.75"),
            dict(margin_num=1, margin_den=8, dilation="none", gray="gamma_0.75"),
        ],
        strategies,
    )

    # PART 2C: Exact + box1 + smooth_cross across 3 margins (m=1/32, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "C. Exact + box1 + smooth_cross (m=1/32, 1/16, 1/8)",
        [
            dict(margin_num=1, margin_den=32, dilation="box1", gray="smooth_cross"),
            dict(margin_num=1, margin_den=16, dilation="box1", gray="smooth_cross"),
            dict(margin_num=1, margin_den=8, dilation="box1", gray="smooth_cross"),
        ],
        strategies,
    )

    # PART 2D: Exact + adaptive_mild + smooth_cross across 3 margins (m=1/32, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "D. Exact + adaptive_mild + smooth_cross (m=1/32, 1/16, 1/8)",
        [
            dict(margin_num=1, margin_den=32, dilation="adaptive_mild", gray="smooth_cross"),
            dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross"),
            dict(margin_num=1, margin_den=8, dilation="adaptive_mild", gray="smooth_cross"),
        ],
        strategies,
    )

    # PART 2E: Exact + adaptive_mild + smooth_cross_max across 3 margins (m=1/32, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "E. Exact + adaptive_mild + smooth_cross_max (m=1/32, 1/16, 1/8)",
        [
            dict(margin_num=1, margin_den=32, dilation="adaptive_mild", gray="smooth_cross_max"),
            dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross_max"),
            dict(margin_num=1, margin_den=8, dilation="adaptive_mild", gray="smooth_cross_max"),
        ],
        strategies,
    )

    # PART 2F: Exact + cross1 + smooth_cross_max across 3 margins (m=1/32, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "F. Exact + cross1 + smooth_cross_max (m=1/32, 1/16, 1/8)",
        [
            dict(margin_num=1, margin_den=32, dilation="cross1", gray="smooth_cross_max"),
            dict(margin_num=1, margin_den=16, dilation="cross1", gray="smooth_cross_max"),
            dict(margin_num=1, margin_den=8, dilation="cross1", gray="smooth_cross_max"),
        ],
        strategies,
    )

    # PART 2G: Exact + adaptive + raw across 3 margins (m=0, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "G. Exact + adaptive + raw (m=0, 1/16, 1/8)",
        [
            dict(margin_num=0, margin_den=16, dilation="adaptive", gray="raw"),
            dict(margin_num=1, margin_den=16, dilation="adaptive", gray="raw"),
            dict(margin_num=1, margin_den=8, dilation="adaptive", gray="raw"),
        ],
        strategies,
    )

    # PART 2H: Exact + adaptive_mild + smooth_cross across 3 margins (m=0, 1/16, 1/8)
    eval_multiscale_dual(
        real_data,
        synth_data,
        "H. Exact + adaptive_mild + smooth_cross (m=0, 1/16, 1/8)",
        [
            dict(margin_num=0, margin_den=16, dilation="adaptive_mild", gray="smooth_cross"),
            dict(margin_num=1, margin_den=16, dilation="adaptive_mild", gray="smooth_cross"),
            dict(margin_num=1, margin_den=8, dilation="adaptive_mild", gray="smooth_cross"),
        ],
        strategies,
    )


if __name__ == "__main__":
    main()
