"""Step 2: Verify bit-exact parity between PIC18F4520 dataset records and offline C/Python."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pic_sim import (
    CReferenceBridge,
    REPO_ROOT,
    predict_multiscale,
    unpack_bitmap_bytes,
)

DATASET_PATH = REPO_ROOT / "dataset" / "handwritten_data.jsonl"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    records = load_dataset()
    c_ref = CReferenceBridge()

    total = len(records)
    py_exact = 0
    c_exact = 0
    mismatches = []

    mode_correct = [0, 0, 0]
    pic_correct = 0
    per_digit_preds: dict[int, list[int]] = {d: [] for d in range(10)}
    dup_modes_count = 0

    for idx, rec in enumerate(records):
        raw = bytes.fromhex(rec["bitmap_hex"])
        grid = unpack_bitmap_bytes(raw)

        py_res = predict_multiscale(grid, apply_rotate180=True)
        c_res = c_ref.predict_grid(grid, apply_rotate180=True)

        # Check duplicate mode images (due to cell*8 rounding)
        imgs = [tuple(m["image"]) for m in rec["modes"]]
        if len(set(imgs)) < 3:
            dup_modes_count += 1

        # Compare both Python and C against PIC ground truth record
        for engine_name, res in (("Python", py_res), ("C", c_res)):
            ok = True
            if not res.nonempty:
                ok = False
                mismatches.append((idx, engine_name, "empty"))
            if res.best_mode != rec["selected_mode"]:
                ok = False
                mismatches.append((idx, engine_name, f"selected_mode {res.best_mode} != {rec['selected_mode']}"))
            if res.best_digit != rec["prediction"]:
                ok = False
                mismatches.append((idx, engine_name, f"prediction {res.best_digit} != {rec['prediction']}"))
            for m_idx, mode_rec in enumerate(rec["modes"]):
                if res.mode_imgs[m_idx].tolist() != mode_rec["image"]:
                    ok = False
                    mismatches.append((idx, engine_name, f"mode {m_idx} image mismatch"))
                if res.mode_scores[m_idx].tolist() != mode_rec["scores"]:
                    ok = False
                    mismatches.append((idx, engine_name, f"mode {m_idx} scores mismatch"))
                if res.mode_gaps[m_idx] != mode_rec["gap"]:
                    ok = False
                    mismatches.append((idx, engine_name, f"mode {m_idx} gap mismatch"))
                if res.mode_digits[m_idx] != mode_rec["prediction"]:
                    ok = False
                    mismatches.append((idx, engine_name, f"mode {m_idx} pred mismatch"))
            if ok:
                if engine_name == "Python":
                    py_exact += 1
                else:
                    c_exact += 1

        label = rec["label"]
        per_digit_preds[label].append(rec["prediction"])
        if rec["prediction"] == label:
            pic_correct += 1
        for m_idx in range(3):
            if rec["modes"][m_idx]["prediction"] == label:
                mode_correct[m_idx] += 1

    print(f"Dataset: {DATASET_PATH} ({total} samples)")
    print(f"Python vs PIC exact match (8x8 images, 10 scores, gaps, mode, pred): {py_exact}/{total}")
    print(f"C ref  vs PIC exact match (8x8 images, 10 scores, gaps, mode, pred): {c_exact}/{total}")
    if mismatches:
        print("MISMATCHES:")
        for m in mismatches[:20]:
            print(" ", m)
        raise SystemExit(1)

    print("\nBaseline Accuracy (reproduced from PIC dataset):")
    print(f"  Margin 1/8  (div=8) : {mode_correct[0]:2d}/{total} ({mode_correct[0]/total*100:.1f}%)")
    print(f"  Margin 1/16 (div=16): {mode_correct[1]:2d}/{total} ({mode_correct[1]/total*100:.1f}%)")
    print(f"  No Margin   (div=0) : {mode_correct[2]:2d}/{total} ({mode_correct[2]/total*100:.1f}%)")
    print(f"  Max Gap (PIC cur)   : {pic_correct:2d}/{total} ({pic_correct/total*100:.1f}%)")
    print(f"  Samples with >=2 identical modes (due to cell*8 rounding): {dup_modes_count}/{total}")

    print("\nPer-digit Baseline Predictions:")
    for d in range(10):
        preds = per_digit_preds[d]
        c = sum(p == d for p in preds)
        print(f"  Digit {d}: {preds} -> {c}/{len(preds)} ({c/len(preds)*100:.0f}%)")


if __name__ == "__main__":
    main()
