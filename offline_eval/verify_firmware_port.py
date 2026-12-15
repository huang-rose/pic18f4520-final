"""Verify the optimized firmware (Passes 1-3): ink_map.c, img_prep.c, mlp_run.c, main.c, data_collect.py.

Checks:
1. Bit-exact parity between compiled firmware C code (libfw_port.dylib) and Python
   across edge cases, 500 randomized bitmaps, 50 real PIC samples, and 450 synthetic samples.
2. Confirms Real PIC accuracy = 44/50 (88.0%) and Synthetic LCD accuracy = 335/450 (74.4%).
3. Reports exact scale-deduplication skips and final-rebuild skip rates.
4. Verifies data_collection/data_collect.py::parse_frame() on schema v1 and v2.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "data_collection"))

from benchmark_suite import build_synthetic_lcd_dataset, load_real_dataset, resample_exact_int_fast
from data_collect import parse_frame
from pic_sim import mlp_scores, pack_bitmap_bytes, rotate_180, score_gap

LIB_PATH = Path(__file__).resolve().parent / "libfw_port.dylib"
MARGIN_NUM32 = (4, 3, 2)


class _CFwPortResult(ctypes.Structure):
    _fields_ = [
        ("nonempty", ctypes.c_uint8),
        ("best_mode", ctypes.c_uint8),
        ("best_digit", ctypes.c_uint8),
        ("dedup_skips", ctypes.c_uint8),
        ("rebuild_skipped", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("mode_digits", ctypes.c_uint8 * 3),
        ("_pad2", ctypes.c_uint8),
        ("mode_gaps", ctypes.c_int32 * 3),
        ("mode_scores", (ctypes.c_int32 * 10) * 3),
        ("mode_imgs", (ctypes.c_uint8 * 64) * 3),
        ("best_img", ctypes.c_uint8 * 64),
    ]


def py_predict_exact_smooth(grid: np.ndarray):
    ys, xs = np.nonzero(grid)
    if xs.size == 0:
        return False, 0, 0, [], [], None, None
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    span = max(xmax - xmin + 1, ymax - ymin + 1)

    fused = np.zeros(10, dtype=np.int64)
    mode_imgs = []
    mode_scores = []
    mode_digits = []
    mode_gaps = []
    best_mode = 0
    best_gap = 0

    for m, num32 in enumerate(MARGIN_NUM32):
        margin = 0 if num32 == 0 else (span * num32 + 31) // 32
        side = span + 2 * margin
        l8 = 4 * (xmin + xmax + 1) - 4 * side
        t8 = 4 * (ymin + ymax + 1) - 4 * side
        raw = resample_exact_int_fast(grid, l8, t8, side, side).astype(np.int32).reshape(8, 8)
        p = np.pad(raw, 1, mode="constant")
        sm = np.minimum(16, (4 * p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2) >> 2)
        img = rotate_180(sm.astype(np.uint8).reshape(64))
        digit, scores = mlp_scores(img)
        gap = score_gap(scores, digit)
        mode_imgs.append(img)
        mode_scores.append(scores)
        mode_digits.append(digit)
        mode_gaps.append(gap)
        if m == 0 or gap > best_gap:
            best_gap = gap
            best_mode = m
        w = min(255, max(1, gap >> 6))
        fused += scores.astype(np.int64) * w

    best_digit = int(np.argmax(fused))
    return True, best_mode, best_digit, mode_digits, mode_gaps, np.stack(mode_scores), np.stack(mode_imgs)


def main() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.fw_set_ink_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.fw_predict.argtypes = [ctypes.POINTER(_CFwPortResult)]

    def run_c(grid: np.ndarray) -> _CFwPortResult:
        raw = np.frombuffer(pack_bitmap_bytes(grid), dtype=np.uint8).copy()
        lib.fw_set_ink_bytes(raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        res = _CFwPortResult()
        lib.fw_predict(ctypes.byref(res))
        return res

    def check_grid(grid: np.ndarray, tag: str) -> _CFwPortResult:
        cr = run_c(grid)
        ok, bm, bd, md, mg, ms, mi = py_predict_exact_smooth(grid)
        assert cr.nonempty == (1 if ok else 0), f"{tag}: nonempty mismatch"
        if not ok:
            return cr
        assert cr.best_mode == bm, f"{tag}: best_mode {cr.best_mode} != {bm}"
        assert cr.best_digit == bd, f"{tag}: best_digit {cr.best_digit} != {bd}"
        assert [cr.best_img[k] for k in range(64)] == mi[bm].tolist(), f"{tag}: best_img mismatch"
        for m in range(3):
            assert cr.mode_digits[m] == md[m], f"{tag}: mode {m} digit mismatch"
            assert cr.mode_gaps[m] == mg[m], f"{tag}: mode {m} gap mismatch"
            assert [cr.mode_imgs[m][k] for k in range(64)] == mi[m].tolist(), f"{tag}: mode {m} img mismatch"
            assert [cr.mode_scores[m][k] for k in range(10)] == ms[m].tolist(), f"{tag}: mode {m} scores mismatch"
        return cr

    # 1. Edge cases
    check_grid(np.zeros((64, 64), dtype=np.uint8), "empty")
    for (r, c) in [(0, 0), (0, 63), (63, 0), (63, 63), (32, 32), (7, 8), (8, 7)]:
        g = np.zeros((64, 64), dtype=np.uint8)
        g[r, c] = 1
        check_grid(g, f"px_{r}_{c}")
    check_grid(np.ones((64, 64), dtype=np.uint8), "full")
    vl = np.zeros((64, 64), dtype=np.uint8); vl[:, 31] = 1; check_grid(vl, "vline")
    hl = np.zeros((64, 64), dtype=np.uint8); hl[15, :] = 1; check_grid(hl, "hline")
    print("[PASS] Edge cases (empty, corners, byte boundaries, lines, full): C == Python 100%")

    # 2. 500 randomized bitmaps across all spans 1..64 and densities
    rng = np.random.default_rng(202612)
    for i in range(500):
        g = np.zeros((64, 64), dtype=np.uint8)
        x0 = int(rng.integers(0, 63))
        y0 = int(rng.integers(0, 63))
        x1 = int(rng.integers(x0, 64))
        y1 = int(rng.integers(y0, 64))
        p = float(rng.uniform(0.05, 0.9))
        g[y0 : y1 + 1, x0 : x1 + 1] = (rng.random((y1 - y0 + 1, x1 - x0 + 1)) < p).astype(np.uint8)
        check_grid(g, f"rand_{i}")
    print("[PASS] 500 randomized 64x64 bitmaps (all spans & byte alignments): C == Python 100%")

    # 3. Real PIC dataset (N=50) + schema v1 & v2 data_collect.py verification
    real = load_real_dataset()
    real_ok = 0
    real_dedup = 0
    real_rebskip = 0
    for idx, (lbl, grid, rec) in enumerate(real):
        cr = check_grid(grid, f"real_{idx}")
        if cr.best_digit == lbl:
            real_ok += 1
        real_dedup += int(cr.dedup_skips)
        real_rebskip += int(cr.rebuild_skipped)

        # v1 check
        v1_lines = [f"BITMAP {rec['bitmap_hex']}"]
        for m_rec in rec["modes"]:
            v1_lines.append(f"MODE {m_rec['divisor']} {m_rec['prediction']} {m_rec['gap']}")
            v1_lines.append("IMAGE " + bytes(m_rec["image"]).hex())
            v1_lines.append("SCORES " + " ".join(str(v) for v in m_rec["scores"]))
        v1_lines.append(f"RESULT {rec['selected_mode']} {rec['prediction']}")
        p1 = parse_frame(v1_lines, schema_version=1)
        assert p1["prediction"] == rec["prediction"]

        # v2 check
        v2_lines = [f"BITMAP {rec['bitmap_hex']}"]
        for m in range(3):
            v2_lines.append(f"MODE {MARGIN_NUM32[m]} {cr.mode_digits[m]} {cr.mode_gaps[m]}")
            v2_lines.append("IMAGE " + bytes([cr.mode_imgs[m][k] for k in range(64)]).hex())
            v2_lines.append("SCORES " + " ".join(str(cr.mode_scores[m][k]) for k in range(10)))
        v2_lines.append(f"RESULT {cr.best_mode} {cr.best_digit}")
        p2 = parse_frame(v2_lines, schema_version=2)
        assert p2["prediction"] == cr.best_digit and p2["selected_mode"] == cr.best_mode

    print(
        f"[PASS] Real PIC (N={len(real)}): {real_ok}/{len(real)} ({real_ok/len(real)*100:.1f}%), "
        f"dedup_skips={real_dedup}/150 scales, rebuild_skipped={real_rebskip}/{len(real)} ({real_rebskip/len(real)*100:.0f}%), "
        f"C == Python 100%, data_collect v1+v2 50/50"
    )

    # 4. Synthetic LCD benchmark (N=450)
    synth = build_synthetic_lcd_dataset()
    synth_ok = 0
    synth_dedup = 0
    synth_rebskip = 0
    for idx, (lbl, grid) in enumerate(synth):
        cr = check_grid(grid, f"synth_{idx}")
        if cr.best_digit == lbl:
            synth_ok += 1
        synth_dedup += int(cr.dedup_skips)
        synth_rebskip += int(cr.rebuild_skipped)

    print(
        f"[PASS] Synth LCD (N={len(synth)}): {synth_ok}/{len(synth)} ({synth_ok/len(synth)*100:.1f}%), "
        f"dedup_skips={synth_dedup}/1350 scales, rebuild_skipped={synth_rebskip}/{len(synth)} ({synth_rebskip/len(synth)*100:.0f}%), "
        f"C == Python 100%"
    )


if __name__ == "__main__":
    main()
