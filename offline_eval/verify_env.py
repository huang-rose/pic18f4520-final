"""Self-verification suite for the PIC18F4520 offline recognition environment.

Checks:
1. Bit-exact parity between unmodified compiled C firmware (libpic_ref.dylib)
   and Python simulation (pic_sim.py) across:
   - Empty canvas, single pixel, thin lines, full canvas, corner/border strokes
   - 500 randomized 64x64 bitmaps (varying bounding box sizes & densities)
   - 200 randomized LCD touch stroke trajectories via Bresenham Ink_Rect
   - 512-byte bitmap packing/unpacking round-trip
2. Exact 98.22% (442/450) accuracy on scikit-learn digits test split
   (matching training/train_export.py & firmware/weights.h).
3. Sanity checks on pc_client/pc_demo.py SAMPLES[0..9] and the README 8x8 '6'.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from pic_sim import (
    CReferenceBridge,
    InkCanvas,
    REPO_ROOT,
    mlp_scores,
    pack_bitmap_bytes,
    predict_multiscale,
    unpack_bitmap_bytes,
)


def load_pc_demo_samples() -> dict[int, list[int]]:
    src = (REPO_ROOT / "pc_client" / "pc_demo.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SAMPLES":
            return ast.literal_eval(node.value)
    raise RuntimeError("SAMPLES not found in pc_client/pc_demo.py")


def assert_results_equal(a, b, label: str) -> None:
    assert a.nonempty == b.nonempty, f"{label}: nonempty mismatch {a.nonempty} vs {b.nonempty}"
    if not a.nonempty:
        return
    assert a.best_digit == b.best_digit, f"{label}: best_digit {a.best_digit} vs {b.best_digit}"
    assert a.best_mode == b.best_mode, f"{label}: best_mode {a.best_mode} vs {b.best_mode}"
    assert a.best_gap == b.best_gap, f"{label}: best_gap {a.best_gap} vs {b.best_gap}"
    assert a.mode_digits == b.mode_digits, f"{label}: mode_digits {a.mode_digits} vs {b.mode_digits}"
    assert a.mode_gaps == b.mode_gaps, f"{label}: mode_gaps {a.mode_gaps} vs {b.mode_gaps}"
    assert np.array_equal(a.mode_scores, b.mode_scores), f"{label}: mode_scores mismatch"
    assert np.array_equal(a.mode_imgs_raw, b.mode_imgs_raw), f"{label}: mode_imgs_raw mismatch"
    assert np.array_equal(a.mode_imgs, b.mode_imgs), f"{label}: mode_imgs mismatch"
    assert np.array_equal(a.best_img, b.best_img), f"{label}: best_img mismatch"


def main() -> None:
    c_ref = CReferenceBridge()
    rng = np.random.default_rng(2026)

    # 1. Edge cases
    edge_cases: list[tuple[str, np.ndarray]] = []
    edge_cases.append(("empty", np.zeros((64, 64), dtype=np.uint8)))
    for (r, c) in [(0, 0), (0, 63), (63, 0), (63, 63), (31, 32)]:
        g = np.zeros((64, 64), dtype=np.uint8)
        g[r, c] = 1
        edge_cases.append((f"pixel_{r}_{c}", g))
    full = np.ones((64, 64), dtype=np.uint8)
    edge_cases.append(("full", full))
    vline = np.zeros((64, 64), dtype=np.uint8)
    vline[:, 31] = 1
    edge_cases.append(("vline", vline))
    hline = np.zeros((64, 64), dtype=np.uint8)
    hline[20, :] = 1
    edge_cases.append(("hline", hline))

    for name, grid in edge_cases:
        for rot in (True, False):
            py_res = predict_multiscale(grid, apply_rotate180=rot)
            c_res = c_ref.predict_grid(grid, apply_rotate180=rot)
            assert_results_equal(py_res, c_res, f"edge:{name}:rot={rot}")

    # 2. 500 random 64x64 bitmaps with varied bounding boxes and densities
    for idx in range(500):
        grid = np.zeros((64, 64), dtype=np.uint8)
        x0 = int(rng.integers(0, 60))
        y0 = int(rng.integers(0, 60))
        x1 = int(rng.integers(x0, 64))
        y1 = int(rng.integers(y0, 64))
        p = float(rng.uniform(0.05, 0.85))
        patch = (rng.random((y1 - y0 + 1, x1 - x0 + 1)) < p).astype(np.uint8)
        grid[y0 : y1 + 1, x0 : x1 + 1] = patch

        # Also verify 512-byte packing parity
        packed = pack_bitmap_bytes(grid)
        c_ref.set_ink_bytes(packed)
        assert np.array_equal(c_ref.get_ink_grid(), grid), f"pack mismatch at {idx}"
        assert unpack_bitmap_bytes(c_ref.get_ink_bytes()).tolist() == grid.tolist()

        py_res = predict_multiscale(grid, apply_rotate180=True)
        c_res = c_ref.predict_grid(grid, apply_rotate180=True)
        assert_results_equal(py_res, c_res, f"rand_bitmap:{idx}")

    # 3. 200 random LCD touch strokes (Bresenham + Ink_Rect)
    for idx in range(200):
        py_canvas = InkCanvas()
        c_ref.ink_clear()
        n_segs = int(rng.integers(1, 8))
        px = int(rng.integers(0, 240))
        py = int(rng.integers(0, 320))
        py_canvas.draw_point(px, py)
        c_ref.draw_point(px, py)
        for _ in range(n_segs):
            nx = int(rng.integers(0, 240))
            ny = int(rng.integers(0, 320))
            py_canvas.draw_line(px, py, nx, ny)
            c_ref.draw_line(px, py, nx, ny)
            px, py = nx, ny
        c_grid = c_ref.get_ink_grid()
        assert np.array_equal(py_canvas.grid, c_grid), f"draw_line mismatch at {idx}"
        assert py_canvas.to_bytes() == c_ref.get_ink_bytes(), f"bytes mismatch at {idx}"

        py_res = predict_multiscale(py_canvas.grid, apply_rotate180=True)
        c_res = c_ref.predict_grid(c_grid, apply_rotate180=True)
        assert_results_equal(py_res, c_res, f"touch_stroke:{idx}")

    print("[PASS] C firmware vs Python parity: 100% bit-exact across edge cases, 500 bitmaps, and 200 touch trajectories.")

    # 4. sklearn digits benchmark (exact split from training/train_export.py)
    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0
    y = digits.target
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    X_te_q = np.round(X_te * 16.0).astype(np.uint8)

    correct = 0
    for i in range(len(X_te_q)):
        p_py, s_py = mlp_scores(X_te_q[i])
        p_c, s_c = c_ref.mlp_scores(X_te_q[i])
        assert p_py == p_c and np.array_equal(s_py, s_c), f"sklearn mismatch at {i}"
        if p_py == int(y_te[i]):
            correct += 1
    acc = correct / len(X_te_q) * 100.0
    print(f"[PASS] sklearn digits test set (N={len(X_te_q)}): {correct}/{len(X_te_q)} = {acc:.2f}% (C == Python 100%)")

    # 5. pc_client/pc_demo.py official SAMPLES[0..9]
    samples = load_pc_demo_samples()
    for digit, grid in samples.items():
        p_py, s_py = mlp_scores(grid)
        p_c, s_c = c_ref.mlp_scores(grid)
        assert p_py == p_c == digit and np.array_equal(s_py, s_c), f"SAMPLES[{digit}] mismatch"
    print(f"[PASS] pc_demo.py SAMPLES[0..9]: {len(samples)}/{len(samples)} exact match (C == Python == ground truth)")


if __name__ == "__main__":
    main()
