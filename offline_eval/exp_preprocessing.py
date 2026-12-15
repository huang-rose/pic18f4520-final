"""Step 3: Systematic ablation of image preprocessing improvements on the 50 PIC samples.

All experiments keep the original INT8 MLP weights (firmware/weights.h) FROZEN
and use pure integer-compatible operations suitable for PIC18F4520.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pic_sim import (
    INK_SIZE,
    REPO_ROOT,
    img_prepare_margin,
    mlp_scores,
    rotate_180,
    score_gap,
    unpack_bitmap_bytes,
)

DATASET_PATH = REPO_ROOT / "dataset" / "handwritten_data.jsonl"


def load_records() -> list[tuple[int, np.ndarray, dict]]:
    out = []
    with DATASET_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            grid = unpack_bitmap_bytes(bytes.fromhex(rec["bitmap_hex"]))
            out.append((rec["label"], grid, rec))
    return out


# ---------------------------------------------------------------------------
# Dilation helpers (all realizable on PIC with 0 extra SRAM via neighbor query)
# ---------------------------------------------------------------------------
def dilate_grid(grid: np.ndarray, mode: str, span: int = 0) -> np.ndarray:
    if mode == "none":
        return grid
    g = grid.astype(bool)
    H, W = g.shape

    def shift(arr, dy, dx):
        out = np.zeros_like(arr)
        sy0 = max(0, -dy)
        sy1 = min(H, H - dy)
        sx0 = max(0, -dx)
        sx1 = min(W, W - dx)
        out[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = arr[sy0:sy1, sx0:sx1]
        return out

    def dilate_cross(arr):
        return arr | shift(arr, -1, 0) | shift(arr, 1, 0) | shift(arr, 0, -1) | shift(arr, 0, 1)

    def dilate_box(arr, r: int):
        res = np.zeros_like(arr)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                res |= shift(arr, dy, dx)
        return res

    def dilate_oct(arr, r: int):
        """Disk/octagon dilation: |dx|+|dy| <= r+1 for r=2 (rounded 5x5)."""
        res = np.zeros_like(arr)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) + abs(dy) <= r + 1:
                    res |= shift(arr, dy, dx)
        return res

    if mode == "cross1":
        return dilate_cross(g).astype(np.uint8)
    if mode == "box1":
        return dilate_box(g, 1).astype(np.uint8)
    if mode == "oct2":
        return dilate_oct(g, 2).astype(np.uint8)
    if mode == "box2":
        return dilate_box(g, 2).astype(np.uint8)
    if mode == "adaptive":
        # Scale stroke thickness proportionally to digit span:
        #   span < 20  -> none (2px stroke is already >=10% of span)
        #   20 <= span < 36 -> box1 (widens 2px -> 4px, ~12-18% of span)
        #   span >= 36 -> oct2 (widens 2px -> 5-6px, ~12-15% of span)
        if span < 20:
            return g.astype(np.uint8)
        elif span < 36:
            return dilate_box(g, 1).astype(np.uint8)
        else:
            return dilate_oct(g, 2).astype(np.uint8)
    if mode == "adaptive_mild":
        #   span < 18  -> none
        #   18 <= span < 30 -> cross1
        #   span >= 30 -> box1
        if span < 18:
            return g.astype(np.uint8)
        elif span < 30:
            return dilate_cross(g).astype(np.uint8)
        else:
            return dilate_box(g, 1).astype(np.uint8)
    if mode == "adaptive_strong":
        #   span < 16 -> cross1
        #   16 <= span < 32 -> box1
        #   span >= 32 -> box2
        if span < 16:
            return dilate_cross(g).astype(np.uint8)
        elif span < 32:
            return dilate_box(g, 1).astype(np.uint8)
        else:
            return dilate_box(g, 2).astype(np.uint8)
    raise ValueError(f"Unknown dilation mode: {mode}")


# ---------------------------------------------------------------------------
# Exact integer fractional-area resampling (8x sub-pixel grid, ZERO float!)
# ---------------------------------------------------------------------------
def resample_exact_int(
    grid: np.ndarray,
    left8: int,
    top8: int,
    side_x: int,
    side_y: int,
    gain_num: int = 16,
    gain_den: int = 1,
) -> np.ndarray:
    """Exact area integration of binary 64x64 grid onto 8x8 using pure integer math.

    Coordinates are scaled by 8:
      - source pixel (sx, sy) covers [8*sx, 8*(sx+1)) x [8*sy, 8*(sy+1))
      - output cell (gx, gy) covers [left8 + gx*side_x, left8 + (gx+1)*side_x)
                                 x  [top8  + gy*side_y, top8  + (gy+1)*side_y)
      - cell area in sub-pixels is side_x * side_y.
    """
    out = np.zeros(64, dtype=np.uint8)
    area = side_x * side_y
    if area <= 0:
        return out
    denom = area * gain_den
    half = denom // 2

    for gy in range(8):
        y0_8 = top8 + gy * side_y
        y1_8 = y0_8 + side_y
        sy_start = max(0, y0_8 // 8)
        sy_end = min(INK_SIZE - 1, (y1_8 - 1) // 8)
        for gx in range(8):
            x0_8 = left8 + gx * side_x
            x1_8 = x0_8 + side_x
            sx_start = max(0, x0_8 // 8)
            sx_end = min(INK_SIZE - 1, (x1_8 - 1) // 8)
            acc = 0
            for sy in range(sy_start, sy_end + 1):
                oy = min((sy + 1) * 8, y1_8) - max(sy * 8, y0_8)
                if oy <= 0:
                    continue
                row = grid[sy]
                for sx in range(sx_start, sx_end + 1):
                    if row[sx]:
                        ox = min((sx + 1) * 8, x1_8) - max(sx * 8, x0_8)
                        if ox > 0:
                            acc += ox * oy
            val = (acc * gain_num + half) // denom
            out[gy * 8 + gx] = 16 if val > 16 else val
    return out


def apply_gray_transform(img: np.ndarray, gray_mode: str) -> np.ndarray:
    """Integer grayscale mappings 0..16 -> 0..16."""
    arr = img.astype(np.int32)
    if gray_mode == "raw":
        return arr.astype(np.uint8)
    if gray_mode == "max_norm":
        m = int(arr.max())
        if m == 0:
            return arr.astype(np.uint8)
        return np.minimum(16, (arr * 16 + m // 2) // m).astype(np.uint8)
    if gray_mode.startswith("gain_"):
        # e.g. gain_1.5 -> (arr * 3 + 1) // 2, gain_2.0 -> arr * 2
        g = float(gray_mode.split("_")[1])
        return np.minimum(16, np.round(arr * g).astype(np.int32)).astype(np.uint8)
    if gray_mode.startswith("gamma_"):
        # 17-entry LUT on PIC!
        gamma = float(gray_mode.split("_")[1])
        lut = np.array([int(round(16.0 * ((v / 16.0) ** gamma))) for v in range(17)], dtype=np.uint8)
        return lut[arr]
    if gray_mode == "norm_gamma075":
        m = int(arr.max())
        if m == 0:
            return arr.astype(np.uint8)
        norm = np.minimum(16, (arr * 16 + m // 2) // m)
        lut = np.array([int(round(16.0 * ((v / 16.0) ** 0.75))) for v in range(17)], dtype=np.uint8)
        return lut[norm]
    if gray_mode == "soft_norm":
        # Normalize toward 16, capped at 2.0x boost so single-pixel noise isn't blown up 16x
        m = int(arr.max())
        if m == 0:
            return arr.astype(np.uint8)
        scale_num = min(32, (16 * 16 + m // 2) // m)  # fixed-point Q4, max 2.0 (32/16)
        return np.minimum(16, (arr * scale_num + 8) // 16).astype(np.uint8)
    raise ValueError(f"Unknown gray_mode: {gray_mode}")


def preprocess_variant(
    grid_raw: np.ndarray,
    *,
    dilation: str = "none",
    crop_mode: str = "exact_square",
    margin_num: int = 0,
    margin_den: int = 16,
    center_mode: str = "bbox",
    gray_mode: str = "raw",
    apply_rot180: bool = True,
) -> np.ndarray:
    """Unified preprocessing pipeline for systematic ablation.

    crop_mode:
      - 'pic_cell8'    : original PIC cell=ceil((span+2*m)/8), side=cell*8
      - 'exact_square' : exact fractional resampling, side_x = side_y = max(w,h) + 2*m
      - 'optdigits_6x8': exact fractional resampling matching sklearn digits geometry:
                         rows fill 0..7 (side_y = h + 2*my),
                         cols fit cols 1..6 (side_x = max(side_y, ceil(w*8/6)) + 2*mx)
      - 'optdigits_aspect': same as optdigits_6x8, plus gentle minimum width clamp
                         for very thin digits like '1'
      - 'fit_6x8_stretch': stretch bbox directly to w_target x h_target (aspect-bounded)
    center_mode:
      - 'bbox'        : bounding box geometric center
      - 'com_x'       : center-of-mass horizontally, bbox vertically
      - 'com_xy'      : center-of-mass both x and y (clamped to not clip bbox > 1 cell)
      - 'com_xy_free' : pure center-of-mass x and y
    """
    ys0, xs0 = np.nonzero(grid_raw)
    if xs0.size == 0:
        return np.zeros(64, dtype=np.uint8)
    orig_w = int(xs0.max() - xs0.min() + 1)
    orig_h = int(ys0.max() - ys0.min() + 1)
    orig_span = max(orig_w, orig_h)

    g = dilate_grid(grid_raw, dilation, span=orig_span)
    ys, xs = np.nonzero(g)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    w = xmax - xmin + 1
    h = ymax - ymin + 1
    span = max(w, h)

    if crop_mode == "pic_cell8":
        divisor = 0 if margin_num == 0 else (margin_den // margin_num)
        _, raw8 = img_prepare_margin(g, divisor)
        img = rotate_180(raw8) if apply_rot180 else raw8
        return apply_gray_transform(img, gray_mode)

    margin = 0 if margin_num == 0 else (span * margin_num + margin_den - 1) // margin_den

    if crop_mode == "exact_square":
        side_x = span + 2 * margin
        side_y = side_x
    elif crop_mode == "optdigits_6x8":
        # Vertical fills 8 rows (+ vertical margin if any); horizontal ensures w <= 6/8 of side_x
        side_y = h + 2 * margin
        min_side_x_for_6cols = (w * 8 + 5) // 6  # so w fits in 6 cols (cols 1..6)
        side_x = max(side_y, min_side_x_for_6cols)
    elif crop_mode == "optdigits_6x8_no_vm":
        # Zero vertical margin (matches sklearn 100% row0/row7), horizontal margin applied only to side_x
        side_y = h
        min_side_x = (w * 8 + 5) // 6
        side_x = max(h + 2 * margin, min_side_x)
    elif crop_mode == "fit_6x8":
        # Anisotropic: vertical fills 8 rows, horizontal fills 6 cols (with min width guard)
        side_y = h + 2 * margin
        eff_w = max(w, h // 3)  # don't over-stretch razor-thin '1' into a solid 6-col block!
        side_x = (eff_w * 8 + 5) // 6 + 2 * margin
    else:
        raise ValueError(f"Unknown crop_mode: {crop_mode}")

    # Centering in 8x sub-pixel coordinates:
    # bbox spans [8*xmin, 8*(xmax+1)), center = 4*(xmin + xmax + 1)
    # window spans [left8, left8 + 8*side_x), center = left8 + 4*side_x
    bbox_left8 = 4 * (xmin + xmax + 1) - 4 * side_x
    bbox_top8 = 4 * (ymin + ymax + 1) - 4 * side_y

    if center_mode == "bbox":
        left8, top8 = bbox_left8, bbox_top8
    else:
        # Center of mass of pixel centers (x + 0.5, y + 0.5) in 8x coords = (8*x + 4, 8*y + 4)
        n_ink = int(xs.size)
        cx8 = (int(xs.sum()) * 8 + 4 * n_ink + n_ink // 2) // n_ink
        cy8 = (int(ys.sum()) * 8 + 4 * n_ink + n_ink // 2) // n_ink
        com_left8 = cx8 - 4 * side_x
        com_top8 = cy8 - 4 * side_y
        if center_mode == "com_x":
            left8, top8 = com_left8, bbox_top8
        elif center_mode == "com_xy_free":
            left8, top8 = com_left8, com_top8
        elif center_mode == "com_xy_clamped":
            # Keep entire bbox inside window if possible
            min_l = 8 * (xmax + 1) - 8 * side_x
            max_l = 8 * xmin
            min_t = 8 * (ymax + 1) - 8 * side_y
            max_t = 8 * ymin
            left8 = min(max(com_left8, min_l), max_l) if min_l <= max_l else bbox_left8
            top8 = min(max(com_top8, min_t), max_t) if min_t <= max_t else bbox_top8
        elif center_mode == "com_x_clamped":
            min_l = 8 * (xmax + 1) - 8 * side_x
            max_l = 8 * xmin
            left8 = min(max(com_left8, min_l), max_l) if min_l <= max_l else bbox_left8
            top8 = bbox_top8
        else:
            raise ValueError(f"Unknown center_mode: {center_mode}")

    raw8 = resample_exact_int(g, left8, top8, side_x, side_y)
    img = rotate_180(raw8) if apply_rot180 else raw8
    return apply_gray_transform(img, gray_mode)


def eval_single(records, name: str, **kwargs) -> tuple[int, dict[int, int], float, float]:
    correct = 0
    per_digit = {d: 0 for d in range(10)}
    sums = []
    maxs = []
    for lbl, grid, _ in records:
        img = preprocess_variant(grid, **kwargs)
        pred, _ = mlp_scores(img)
        if pred == lbl:
            correct += 1
            per_digit[lbl] += 1
        sums.append(int(img.sum()))
        maxs.append(int(img.max()))
    acc = correct / len(records) * 100.0
    per_str = " ".join(f"{d}:{per_digit[d]}" for d in range(10))
    print(f"{name:44s} | {correct:2d}/50 ({acc:5.1f}%) | sum={np.mean(sums):5.1f} max={np.mean(maxs):4.1f} | {per_str}")
    return correct, per_digit, float(np.mean(sums)), float(np.mean(maxs))


def main() -> None:
    records = load_records()

    print("=== A. Baseline PIC single-scale modes ===")
    eval_single(records, "PIC baseline div=8  (margin 1/8)", crop_mode="pic_cell8", margin_num=1, margin_den=8)
    eval_single(records, "PIC baseline div=16 (margin 1/16)", crop_mode="pic_cell8", margin_num=1, margin_den=16)
    eval_single(records, "PIC baseline div=0  (no margin)", crop_mode="pic_cell8", margin_num=0, margin_den=16)

    print("\n=== B. Resampling geometry (no dilation, raw grayscale) ===")
    for cm in ("exact_square", "optdigits_6x8", "optdigits_6x8_no_vm", "fit_6x8"):
        for mn, md in [(0, 16), (1, 16), (1, 8)]:
            eval_single(records, f"{cm} m={mn}/{md}", crop_mode=cm, margin_num=mn, margin_den=md)

    print("\n=== C. Grayscale conversion only (on exact_square m=0 & optdigits_6x8 m=0) ===")
    for cm in ("pic_cell8", "exact_square", "optdigits_6x8"):
        for gm in ("raw", "max_norm", "soft_norm", "gain_1.5", "gain_2.0", "gain_2.5", "gamma_0.6", "gamma_0.75", "norm_gamma075"):
            eval_single(records, f"{cm} m=0 gray={gm}", crop_mode=cm, margin_num=0, margin_den=16, gray_mode=gm)

    print("\n=== D. Stroke dilation (on exact_square m=0 & optdigits_6x8 m=0, raw vs max_norm) ===")
    for cm in ("exact_square", "optdigits_6x8"):
        for dil in ("none", "cross1", "box1", "oct2", "box2", "adaptive_mild", "adaptive", "adaptive_strong"):
            for gm in ("raw", "max_norm"):
                eval_single(records, f"{cm} dil={dil} gray={gm}", crop_mode=cm, margin_num=0, margin_den=16, dilation=dil, gray_mode=gm)

    print("\n=== E. Centering methods (on best candidates) ===")
    for cm, dil, gm in [
        ("exact_square", "box1", "max_norm"),
        ("optdigits_6x8", "box1", "max_norm"),
        ("optdigits_6x8", "adaptive", "max_norm"),
        ("optdigits_6x8", "adaptive", "raw"),
        ("fit_6x8", "adaptive", "max_norm"),
    ]:
        for cen in ("bbox", "com_x", "com_x_clamped", "com_xy_clamped", "com_xy_free"):
            eval_single(records, f"{cm} {dil} {gm} cen={cen}", crop_mode=cm, margin_num=0, margin_den=16, dilation=dil, gray_mode=gm, center_mode=cen)


if __name__ == "__main__":
    main()
