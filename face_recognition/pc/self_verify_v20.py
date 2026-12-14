"""
Standalone PC Webcam Self-Verification for PIC18F4520 v22 (No UART Hardware Required).

Runs the exact PIC18 v22 pipeline locally:
  1. Centered square / manual guide mask 48x48 Y sampling (INTER_NEAREST, zero Haar/YuNet)
  2. Dual-branch 512d (5x5 d=2 CW 256d + 3x3 Bit-LBP 256d) -> 24 -> 24 ResMLP int8 from f.h
  3. PIC18 predict_openset() cosine thresholds, 2-frame hysteresis, and live per-class scores

Usage:
  python3 pc/self_verify_v20.py                         # live webcam verification
  python3 pc/self_verify_v20.py --load-dir my_dir --4view --open-th 45
  python3 pc/self_verify_v20.py --self-test             # headless verification without webcam
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from oneshot_finetune import DEFAULT_DIR, generate_4shot_id_views
from test_face_uart import (
    GUIDE_BOX_FRAC,
    VirtualPIC18Port,
    apply_face_guide_overlay,
    crop_fixed_fov,
    crop_guide_box,
    crop_imported_view,
    read_fw_thresholds,
)


class PIC18Simulator:
    """Host-side bit-exact mirror of PIC18F4520 v22 main.c (backed by VirtualPIC18Port)."""

    def __init__(self, max_slots=20, open_th=None, hold_th=None, min_gap=None):
        self._chip = VirtualPIC18Port(
            max_slots=max_slots,
            open_th=open_th,
            hold_th=hold_th,
            min_gap=min_gap,
        )
        self.max_slots = self._chip.max_slots
        self.open_th = self._chip.open_th
        self.hold_th = self._chip.hold_th
        self.min_gap = self._chip.min_gap
        self._haar_lib = None
        self.slots = self._chip.slots
        self.last_scores = self._chip.last_scores

    def reset(self):
        self._chip.reset_eeprom()
        self.last_scores = self._chip.last_scores

    def locate(self, roi_bgr: np.ndarray):
        """Return centered square 48x48 Y image (INTER_NEAREST)."""
        roi_y = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YUV)[:, :, 0]
        h, w = roi_y.shape[:2]
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        y48 = cv2.resize(roi_y[y0:y0 + side, x0:x0 + side], (48, 48), interpolation=cv2.INTER_NEAREST)
        return 100, 0, 0, 24, y48, (x0, y0, side, side)

    def embed(self, y48: np.ndarray) -> np.ndarray:
        return self._chip.embed(y48)

    def enroll(self, cls_id: int, y48: np.ndarray):
        """Mirror main.c TRAIN48_V15 + enroll_slot() bit-for-bit."""
        var_ok, status, msg = self._chip.enroll_frame(cls_id, y48)
        self.last_scores = self._chip.last_scores
        return (var_ok and status not in (0, 254)), msg

    def enroll_4view(self, cls_id: int, y48: np.ndarray):
        views = generate_4shot_id_views(y48)
        ok_cnt = 0
        for v in views:
            ok, _ = self.enroll(cls_id, v)
            if ok:
                ok_cnt += 1
        return ok_cnt

    def predict(self, y48: np.ndarray):
        """Mirror main.c PREDICT48_V15 + predict_openset() bit-for-bit -> (pred_ch, sim_pct, gap_pct)."""
        _, pred_ch, sim_pct, gap_pct = self._chip.predict_frame(y48)
        self.last_scores = self._chip.last_scores
        return pred_ch, sim_pct, gap_pct

    def scores_packet(self) -> bytes:
        return self._chip.scores_packet()


def preload_directory(sim: PIC18Simulator, img_dir: Path, use_4view: bool):
    if not img_dir.exists():
        print(f"[preload] Directory not found: {img_dir}")
        return
    files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    loaded = 0
    for p in files:
        m = re.match(r"^(\d+)[_-]", p.name)
        cls_id = int(m.group(1)) % 10 if m else 0
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        conf, _, _, bsz, y48, _ = sim.locate(bgr)
        if y48 is None or not bsz:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            y48 = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        if use_4view:
            n = sim.enroll_4view(cls_id, y48)
            print(f"[preload] ID {cls_id} <- {p.name} (4-view, +{n} slots, loc={conf}%)")
        else:
            ok, msg = sim.enroll(cls_id, y48)
            print(f"[preload] ID {cls_id} <- {p.name} (1-shot, {msg}, loc={conf}%)")
        loaded += 1
    if loaded == 0:
        print(f"[preload] No images found in {img_dir}")


def run_webcam(sim: PIC18Simulator, cam_idx: int, manual_guide: bool = True):
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera #{cam_idx}")

    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    cls_id = 0
    saved_idx = 0
    cam_zoom = 1.0
    stats = {"tp": 0, "id_total": 0, "fa": 0, "stranger_total": 0}
    win = "PIC18 v22 Self-Verify (Dual-512d + ResMLP)"
    print("Webcam ready: [0-9] ID | [r] 1-Shot | [4] 4-View | [t] Test-ID | [u] Test-Stranger | [m] Mask/Square | [+/-] Zoom [z] 1.0x | [s] Save | [c] Clear | [q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            mirrored = cv2.flip(frame, 1)
            sq_bgr = crop_imported_view(mirrored, cam_zoom, 0.0, 0.0)

            if manual_guide:
                guide_bgr, _ = crop_guide_box(sq_bgr, GUIDE_BOX_FRAC)
                sub = cv2.resize(guide_bgr, (48, 48), interpolation=cv2.INTER_NEAREST)
                y48 = cv2.cvtColor(sub, cv2.COLOR_BGR2YUV)[:, :, 0]
                pred_ch, sim_pct, gap_pct = sim.predict(y48)
                box_color = (72, 214, 156) if pred_ch != "?" else (0, 200, 255)
                vis = apply_face_guide_overlay(sq_bgr, GUIDE_BOX_FRAC, box_color)
                save_bgr = guide_bgr
                conf = 100
            else:
                roi_bgr = crop_fixed_fov(mirrored, mirror=False) if abs(cam_zoom - 1.0) < 1e-3 else sq_bgr
                vis = roi_bgr.copy()
                save_bgr = roi_bgr
                conf, _, _, bsz, y48, rect = sim.locate(roi_bgr)
                pred_ch, sim_pct, gap_pct = "?", 0, 0
                if y48 is not None and bsz > 0:
                    pred_ch, sim_pct, gap_pct = sim.predict(y48)
                    x0, y0, cw, ch = rect
                    box_color = (72, 214, 156) if pred_ch != "?" else (0, 200, 255)
                    cv2.rectangle(vis, (x0, y0), (x0 + cw, y0 + ch), box_color, 2)
                else:
                    box_color = (150, 150, 150)

            vh, vw = vis.shape[:2]
            if y48 is not None and vw >= 148 and vh >= 148:
                thumb = cv2.resize(y48, (132, 132), interpolation=cv2.INTER_NEAREST)
                vis[12:144, vw - 144:vw - 12] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(vis, (vw - 144, 12), (vw - 12, 144), box_color, 1)

            mode_tag = "MASK" if manual_guide else "SQUARE"
            if y48 is None:
                status_txt = "NO FACE"
                status_col = (150, 150, 150)
            elif pred_ch == "?":
                status_txt = f"STRANGER (?)  sim={sim_pct}% gap={gap_pct}% [{mode_tag}]"
                status_col = (0, 200, 255)
            else:
                status_txt = f"ID {pred_ch}  sim={sim_pct}% gap={gap_pct}% [{mode_tag}]"
                status_col = (72, 214, 156)

            cv2.rectangle(vis, (0, 0), (max(0, vw - 156), 112), (20, 24, 30), -1)
            cv2.putText(vis, status_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2)

            acc_str = f"{stats['tp']}/{stats['id_total']}" if stats["id_total"] else "-"
            far_str = f"{stats['fa']}/{stats['stranger_total']}" if stats["stranger_total"] else "-"
            info_txt = f"Sel ID:{cls_id}  Slots:{len(sim.slots)}/{sim.max_slots}  Zoom:{cam_zoom:.1f}x  ID:{acc_str}  FAR:{far_str}"
            cv2.putText(vis, info_txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 232, 240), 1)
            if sim.last_scores and y48 is not None:
                sc_str = "Scores: " + "  ".join(f"{c}:{p}%" for c, p in sim.last_scores.items())
            else:
                sc_str = "Scores: (empty)"
            cv2.putText(vis, sc_str, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 220, 255), 1)
            cv2.putText(
                vis,
                "[0-9]ID [r]1S [4]4V [t]ID [u]Str [m]Mode [+/-]Zoom [z]1x [s]Save [c]Clr [q]Quit",
                (12, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (170, 185, 200),
                1,
            )

            cv2.imshow(win, vis)
            key = cv2.waitKey(15) & 0xFF
            if key in (27, ord("q")):
                break
            elif ord("0") <= key <= ord("9"):
                cls_id = key - ord("0")
            elif key in (ord("+"), ord("=")):
                cam_zoom = min(3.0, round(cam_zoom + 0.1, 2))
            elif key in (ord("-"), ord("_")):
                cam_zoom = max(0.6, round(cam_zoom - 0.1, 2))
            elif key == ord("z"):
                cam_zoom = 1.0
            elif key == ord("m"):
                manual_guide = not manual_guide
                print(f"[mode] {'Manual Guide Mask' if manual_guide else 'Full Centered Square'}")
            elif key == ord("r"):
                if y48 is None:
                    print("[enroll] No face locked.")
                else:
                    ok, msg = sim.enroll(cls_id, y48)
                    print(f"[1-shot] ID {cls_id}: {'OK' if ok else 'FAIL'} ({msg})")
            elif key == ord("4"):
                if y48 is None:
                    print("[4-view] No face locked.")
                else:
                    n = sim.enroll_4view(cls_id, y48)
                    print(f"[4-view] ID {cls_id}: enrolled {n} views ({len(sim.slots)}/{sim.max_slots} slots)")
            elif key == ord("t"):
                stats["id_total"] += 1
                hit = (pred_ch == str(cls_id))
                if hit:
                    stats["tp"] += 1
                print(f"[test-ID] expect={cls_id} got={pred_ch} sim={sim_pct}% gap={gap_pct}% -> {'HIT' if hit else 'MISS'}")
            elif key == ord("u"):
                stats["stranger_total"] += 1
                fa = (pred_ch != "?")
                if fa:
                    stats["fa"] += 1
                print(f"[test-Stranger] got={pred_ch} sim={sim_pct}% gap={gap_pct}% -> {'FALSE ACCEPT' if fa else 'REJECT'}")
            elif key == ord("s"):
                saved_idx += 1
                out_p = DEFAULT_DIR / f"{cls_id}_self_{saved_idx:02d}.png"
                cv2.imwrite(str(out_p), save_bgr)
                print(f"[save] {out_p}")
            elif key == ord("c"):
                sim.reset()
                stats = {"tp": 0, "id_total": 0, "fa": 0, "stranger_total": 0}
                print("[clear] Cleared all EEPROM slots & tally.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\n=== Self-Verify Summary ===")
    if stats["id_total"]:
        print(f"Target ID Hit Rate : {stats['tp']}/{stats['id_total']} ({100.0 * stats['tp'] / stats['id_total']:.1f}%)")
    if stats["stranger_total"]:
        print(f"Stranger False Acc : {stats['fa']}/{stats['stranger_total']} ({100.0 * stats['fa'] / stats['stranger_total']:.1f}%)")


def _make_synth_face_64(seed: int, variant: int = 0) -> np.ndarray:
    """Deterministic synthetic textured 64x64 face-like patterns for dataset-free CI self-tests."""
    rng = np.random.default_rng(seed)
    bg_val = 215 if variant == 0 else 80
    img = np.full((64, 64), bg_val, dtype=np.uint8)
    if variant == 0:
        cv2.ellipse(img, (32, 32), (19, 24), 0, 0, 360, 145, -1)
        cv2.circle(img, (24, 24), 3, 25, -1)
        cv2.circle(img, (40, 24), 3, 25, -1)
        cv2.line(img, (32, 24), (32, 37), 80, 2)
        cv2.ellipse(img, (32, 44), (7, 3), 0, 0, 180, 45, 2)
    else:
        cv2.ellipse(img, (32, 34), (16, 20), 0, 0, 360, 195, -1)
        cv2.rectangle(img, (18, 21), (28, 29), 30, 2)
        cv2.rectangle(img, (36, 21), (46, 29), 30, 2)
        cv2.line(img, (28, 25), (36, 25), 30, 2)
        cv2.ellipse(img, (32, 16), (17, 7), 0, 0, 360, 40, -1)
        cv2.line(img, (25, 45), (39, 45), 60, 3)
    noise = rng.normal(0.0, 6.0, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_self_test(sim: PIC18Simulator):
    from retrain_v11 import DATASET_DIR, load_olivetti

    mat_p = DATASET_DIR / "olivettifaces.mat"
    if mat_p.exists():
        oliv = load_olivetti(mat_p)
        im_a0, im_a1, im_b0 = oliv["olivetti_00"][0], oliv["olivetti_00"][1], oliv["olivetti_01"][0]
    else:
        im_a0 = _make_synth_face_64(101, variant=0)
        im_a1 = np.clip(im_a0.astype(np.int16) + 4, 0, 255).astype(np.uint8)
        im_b0 = _make_synth_face_64(202, variant=1)

    def locate_gray(im64):
        im96 = cv2.resize(im64, (96, 96), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(im96, cv2.COLOR_GRAY2BGR)
        return sim.locate(bgr)

    conf, _, _, bsz, y48_a0, rect = locate_gray(im_a0)
    assert conf >= 50 and bsz > 0 and y48_a0 is not None and rect is not None, f"Locate failed: conf={conf}, bsz={bsz}"
    dummy = np.zeros((240, 240, 3), dtype=np.uint8)
    x0, y0, cw, ch = rect
    cv2.rectangle(dummy, (x0, y0), (x0 + cw, y0 + ch), (72, 214, 156), 2)
    guide_crop, (gx0, gy0, gside) = crop_guide_box(dummy, GUIDE_BOX_FRAC)
    overlay = apply_face_guide_overlay(dummy, GUIDE_BOX_FRAC)
    assert guide_crop.shape[:2] == (gside, gside) and overlay.shape == dummy.shape and gx0 > 0 and gy0 > 0
    _, _, _, _, y48_a1, _ = locate_gray(im_a1)
    _, _, _, _, y48_b0, _ = locate_gray(im_b0)
    assert y48_a1 is not None and y48_b0 is not None, "Locate failed on test frames"

    # 1-Shot check
    sim.reset()
    ok, _ = sim.enroll(0, y48_a0)
    assert ok and len(sim.slots) == 1
    pred_same, sim_same, _ = sim.predict(y48_a1)
    assert pred_same == "0", f"1-shot same-person failed: {(pred_same, sim_same)}"

    # 4-View check (main.c merges >=82% views into existing slot) + Stranger separation check
    sim.reset()
    n4 = sim.enroll_4view(0, y48_a0)
    assert n4 == 4 and 1 <= len(sim.slots) <= 4
    pred_4v, sim_4v, _ = sim.predict(y48_a1)
    pred_str, sim_str, _ = sim.predict(y48_b0)
    assert pred_4v == "0" and sim_4v > sim_str, f"4-view check failed: same={(pred_4v, sim_4v)}, stranger={(pred_str, sim_str)}"
    print(f"PASS self_verify_v20 (locate={conf}%, 1-shot={pred_same}/{sim_same}%, 4-view={pred_4v}/{sim_4v}%, stranger={pred_str}/{sim_str}%)")


def main():
    fw_open, fw_hold, fw_gap = read_fw_thresholds()
    ap = argparse.ArgumentParser(description="PC Webcam Self-Verification for PIC18 v22")
    ap.add_argument("--cam", type=int, default=0, help="Camera index (default 0)")
    ap.add_argument("--open-th", "--th", dest="open_th", type=int, default=None, help=f"Open-set similarity threshold %% (default firmware main.c={fw_open})")
    ap.add_argument("--gap", type=int, default=None, help=f"Multi-class margin %% (default firmware main.c={fw_gap})")
    ap.add_argument("--slots", type=int, default=20, choices=(10, 20), help="EEPROM slot capacity (default 20)")
    ap.add_argument("--load-dir", type=Path, default=None, help="Optional folder of <id>_*.png to preload")
    ap.add_argument("--4view", dest="use_4view", action="store_true", help="Preload --load-dir using 4-view augmentation")
    ap.add_argument("--haar", action="store_true", help="Use full centered square crop instead of PC manual guide mask (legacy flag)")
    ap.add_argument("--self-test", action="store_true", help="Run headless verification without webcam")
    args = ap.parse_args()

    open_th = fw_open if args.open_th is None else args.open_th
    hold_th = fw_hold if args.open_th is None else max(0, args.open_th - 8)
    min_gap = fw_gap if args.gap is None else args.gap
    sim = PIC18Simulator(max_slots=args.slots, open_th=open_th, hold_th=hold_th, min_gap=min_gap)
    if args.load_dir is not None:
        preload_directory(sim, args.load_dir, args.use_4view)
    if args.self_test:
        run_self_test(sim)
    else:
        run_webcam(sim, args.cam, manual_guide=not args.haar)


if __name__ == "__main__":
    main()
