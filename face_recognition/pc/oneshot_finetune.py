"""
Level 2 PC-Side One-Shot Fine-Tuning for PIC18F4520 v19 GFNet:
  - --capture <id> [--name <label>]: capture 1 webcam photo into my_faces/<id>_<label>.png
  - --benchmark: verify Level-2 1-shot fine-tuning vs Generic v19 on 5 unseen Olivetti people
  - default (--dir my_faces [--build]): augment 1 photo per target x100, fit Target-Focused
    Joint Fisherface (W_EMB_T, B_EMB) + Shared-Space Glance Ridge (W_GLANCE, B_GLANCE),
    export /face.X/f.h, and optionally compile face.X.production.hex.
"""
import argparse
import ctypes as C
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
import cv2
import numpy as np

from export_v19 import (
    export_fh_v20,
    extract_focus_48,
    load_scut_asian,
    make_light_indoor_augs,
    pic18_embed,
    synth_face_25d_view,
)
from retrain_v11 import DATASET_DIR, PIC, load_olivetti

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DEFAULT_DIR = REPO_ROOT / "samples"


def _l2norm_rows(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float64)
    return Xf / np.maximum(1e-8, np.linalg.norm(Xf, axis=1, keepdims=True))


def _scatter_stats(U: np.ndarray, y: np.ndarray, mu_ref=None):
    F = U.shape[1]
    mu = U.mean(axis=0) if mu_ref is None else mu_ref
    Sw = np.zeros((F, F), dtype=np.float64)
    Sb = np.zeros((F, F), dtype=np.float64)
    n = float(len(U))
    for k in np.unique(y):
        Uk = U[y == k]
        mk = Uk.mean(axis=0)
        d = Uk - mk
        Sw += d.T @ d
        dm = mk - mu
        Sb += len(Uk) * np.outer(dm, dm)
    return mu, Sw / max(1.0, n), Sb / max(1.0, n)


def fit_weighted_fisherface(X_neg, y_neg, X_tgt, y_tgt, alpha_sb=0.35, alpha_sw=0.20, reg=0.025, dims=24):
    """
    Decoupled Weighted Joint Fisherface supporting K >= 1 target identities + N_neg background identities.
    Uses global population mean `mu_neg` (preserving open-set calibration), keeps 80% real multi-pose/BG
    within-class `Sw_neg`, and boosts target separation via `alpha_sb`.
    """
    U_neg = _l2norm_rows(X_neg)
    mu_neg, Sw_neg, Sb_neg = _scatter_stats(U_neg, y_neg)

    if alpha_sb <= 0.0 and alpha_sw <= 0.0:
        Sw, Sb = Sw_neg, Sb_neg
    else:
        U_tgt = _l2norm_rows(X_tgt)
        _, Sw_tgt, Sb_tgt = _scatter_stats(U_tgt, y_tgt, mu_ref=mu_neg)
        Sw = (1.0 - alpha_sw) * Sw_neg + alpha_sw * Sw_tgt
        Sb = (1.0 - alpha_sb) * Sb_neg + alpha_sb * Sb_tgt

    F = U_neg.shape[1]
    Sw_reg = Sw + reg * (np.trace(Sw) / float(F)) * np.eye(F)
    L = np.linalg.cholesky(Sw_reg)
    Linv = np.linalg.inv(L)
    _, vecs = np.linalg.eigh(Linv @ Sb @ Linv.T)
    W = Linv.T @ vecs[:, -dims:][:, ::-1]
    W /= np.maximum(1e-8, np.linalg.norm(W, axis=0, keepdims=True))
    wq = np.clip(np.rint(W * 127.0 / np.abs(W).max()), -127, 127).astype(np.int8)
    bq = np.rint(256.0 * (mu_neg @ wq.astype(np.float64))).astype(np.int32)
    return wq, bq


def fit_weighted_glance_ridge(Xg_neg, Xf_neg, Xg_tgt, Xf_tgt, wf_q, bf_q, w_tgt=0.35, lam=1e-4):
    """Fit target-weighted Ridge mapping 144d Glance -> Focus 24D integer space."""
    Xf = np.vstack([Xf_neg, Xf_tgt])
    Xg = _l2norm_rows(np.vstack([Xg_neg, Xg_tgt]))
    T = np.asarray([pic18_embed(xf, wf_q, bf_q).astype(np.float64) / 120.0 for xf in Xf])

    sw = np.empty(len(Xg), dtype=np.float64)
    sw[:len(Xg_neg)] = (1.0 - w_tgt) / max(1, len(Xg_neg))
    sw[len(Xg_neg):] = w_tgt / max(1, len(Xg_tgt))

    mu_g = np.sum(Xg * sw[:, None], axis=0)
    mu_t = np.sum(T * sw[:, None], axis=0)
    Xc = Xg - mu_g
    Tc = T - mu_t
    d = Xc.shape[1]
    Xw = Xc * sw[:, None]
    Wg = np.linalg.solve(Xw.T @ Xc + lam * np.eye(d), Xw.T @ Tc)
    sc = 127.0 / max(1e-8, np.abs(Wg).max())
    wg_q = np.clip(np.rint(Wg * sc), -127, 127).astype(np.int8)
    bg_q = np.rint(256.0 * (mu_g @ wg_q.astype(np.float64) - sc * mu_t)).astype(np.int32)
    return wg_q, bg_q


def extract_face_roi_128(gray_img: np.ndarray, haar_lib=None):
    """Locate face with PIC18 v19 Haar if available; fallback to padded detection or center crop."""
    h, w = gray_img.shape[:2]
    side = min(h, w)
    x0, y0 = (w - side) // 2, (h - side) // 2
    sq = gray_img[y0:y0 + side, x0:x0 + side]

    if haar_lib is not None:
        y48 = cv2.resize(sq, (48, 48), interpolation=cv2.INTER_NEAREST)
        g24 = (y48.reshape(24, 2, 24, 2).sum(axis=(1, 3)) >> 3).astype(np.uint8)
        out = np.zeros(4, dtype=np.int32)
        haar_lib.run_locate(C.c_void_p(g24.ctypes.data), C.c_void_p(out.ctypes.data))
        if out[0] >= 50 and out[3] > 0:
            bx, by, bsz = int(out[1]), int(out[2]), int(out[3])
            cx = (bx + bsz / 2.0) / 24.0 * side
            cy = (by + bsz / 2.0) / 24.0 * side
            fside = max(48.0, min(float(side), (bsz / 24.0) * side))
            fx0 = max(0, min(side - int(round(fside)), int(round(cx - fside / 2.0))))
            fy0 = max(0, min(side - int(round(fside)), int(round(cy - fside / 2.0))))
            return cv2.resize(sq[fy0:fy0 + int(round(fside)), fx0:fx0 + int(round(fside))],
                              (128, 128), interpolation=cv2.INTER_LINEAR), True
    return cv2.resize(sq, (128, 128), interpolation=cv2.INTER_LINEAR), False


def generate_4shot_id_views(face_gray: np.ndarray) -> list:
    """
    Generate 4 complementary 48x48 uint8 views from 1 ID/frontal photo for Dual-EEPROM enrollment:
      0: clean frontal, 1: -9 deg yaw + right light, 2: +9 deg yaw + left light, 3: +6 deg pitch + overhead light.
    """
    specs = [
        dict(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, light_xy=(0.0, 0.0), glare=0.0, gamma=1.0),
        dict(yaw_deg=-9.0, pitch_deg=0.0, roll_deg=0.0, light_xy=(0.60, -0.25), glare=0.0, gamma=1.0),
        dict(yaw_deg=9.0, pitch_deg=0.0, roll_deg=0.0, light_xy=(-0.60, -0.25), glare=0.0, gamma=1.0),
        dict(yaw_deg=0.0, pitch_deg=6.0, roll_deg=0.0, light_xy=(0.0, -0.65), glare=0.08, gamma=0.92),
    ]
    views = []
    for sp in specs:
        v128 = synth_face_25d_view(face_gray, out_size=128, **sp)
        views.append(cv2.resize(v128, (48, 48), interpolation=cv2.INTER_NEAREST))
    return views


def augment_oneshot_face(face128: np.ndarray, bgs: list, n_aug=100, seed=4520):
    """
    Synthesize `n_aug` realistic PIC18 camera variations from 1 cropped 128x128 face:
    2.5D head turn (+/-12 deg yaw, +/-8 deg pitch, +/-6 deg roll), 3D indoor shading, glare,
    Haar box shift (+/-3.5px @48x48), scale (0.86..1.14x), and 80% light indoor wall blend.
    Returns list of im48_uint8 crops.
    """
    rng = np.random.default_rng(seed)
    s = 128

    samples = [cv2.resize(face128, (48, 48), interpolation=cv2.INTER_NEAREST)]

    _yy, _xx = np.mgrid[0:s, 0:s]
    _r = np.sqrt(((_xx - 63.5) / 50.0) ** 2 + ((_yy - 63.5) / 58.0) ** 2)
    alpha_mask = np.clip((1.08 - _r) / 0.28, 0.0, 1.0).astype(np.float32)

    wall_xx = np.linspace(-1.0, 1.0, 176, dtype=np.float32)[None, :]
    wall_yy = np.linspace(-1.0, 1.0, 176, dtype=np.float32)[:, None]

    for _ in range(n_aug - 1):
        if not bgs or rng.random() < 0.80:
            wall_base = float(rng.uniform(165.0, 240.0))
            wgx, wgy = float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.12, 0.12))
            canvas = np.clip(wall_base * (1.0 + wgx * wall_xx + wgy * wall_yy), 120, 252).astype(np.uint8)
        else:
            bg = cv2.resize(bgs[int(rng.integers(0, len(bgs)))], (176, 176))
            canvas = np.clip(bg.astype(np.float32) * rng.uniform(0.55, 1.1), 0, 255).astype(np.uint8)

        im = cv2.flip(face128, 1) if rng.random() < 0.5 else face128.copy()
        im_w = synth_face_25d_view(
            im,
            yaw_deg=float(rng.uniform(-12.0, 12.0)),
            pitch_deg=float(rng.uniform(-8.0, 8.0)),
            roll_deg=float(rng.uniform(-6.0, 6.0)),
            light_xy=(float(rng.uniform(-0.70, 0.70)), float(rng.uniform(-0.55, 0.40))),
            glare=float(rng.uniform(0.0, 0.08)) if rng.random() < 0.45 else 0.0,
            gamma=float(rng.uniform(0.80, 1.25)),
            out_size=s,
        ).astype(np.float32)
        im_w = np.clip(im_w * rng.uniform(0.86, 1.16) + rng.uniform(-14.0, 14.0), 0.0, 255.0)
        if rng.random() < 0.35:
            im_w = np.clip(im_w + rng.normal(0.0, 5.5, im_w.shape), 0.0, 255.0)

        patch = canvas[24:152, 24:152].astype(np.float32)
        blended = im_w * alpha_mask + patch * (1.0 - alpha_mask)
        canvas[24:152, 24:152] = np.clip(blended, 0, 255).astype(np.uint8)
        crop_side = int(round(128.0 / rng.uniform(0.86, 1.14)))
        dx = int(round(rng.uniform(-9.5, 9.5)))
        dy = int(round(rng.uniform(-9.5, 9.5)))
        x0 = max(0, min(176 - crop_side, 88 + dx - crop_side // 2))
        y0 = max(0, min(176 - crop_side, 88 + dy - crop_side // 2))
        crop = canvas[y0:y0 + crop_side, x0:x0 + crop_side]
        samples.append(cv2.resize(crop, (48, 48), interpolation=cv2.INTER_NEAREST))
    return samples


def load_background_negatives(max_scut_ids=500, max_lfw_ids=260):
    """Extract v20 320d negative classes: SCUT East Asian (500 IDs) + Olivetti (25 IDs)."""
    oliv = load_olivetti(DATASET_DIR / "olivettifaces.mat")
    scut_imgs = load_scut_asian(DATASET_DIR / "scut_asian", max_imgs=max_scut_ids + 100)
    use_scut = len(scut_imgs) >= 300

    lfw = {}
    bgs = []
    with tarfile.open(DATASET_DIR / "lfw-funneled.tgz", "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        counts = {}
        for m in members:
            p = Path(m.name).parent.name
            counts[p] = counts.get(p, 0) + 1
        valid = set(sorted([p for p, c in counts.items() if c >= 4], key=lambda p: -counts[p])[:max_lfw_ids + 40])
        for m in members:
            p = Path(m.name).parent.name
            if p not in valid:
                continue
            im = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if not use_scut:
                lfw.setdefault(p, []).append(im)
            if len(bgs) < 250:
                bgs.append(im[0:80, 0:80])
                bgs.append(im[170:250, 170:250])

    rng = np.random.default_rng(4520)
    oliv_ids = sorted(oliv.keys())
    oliv_neg_ids = oliv_ids[15:]

    Xf, yn = [], []
    cls_idx = 0
    ea_strangers = []
    lfw_test_ids = []

    if use_scut:
        ea_strangers = scut_imgs[:80]
        for im in scut_imgs[80:80 + max_scut_ids]:
            Xf.append(extract_focus_48(cv2.resize(im, (48, 48), cv2.INTER_NEAREST)))
            yn.append(cls_idx)
            for aug in make_light_indoor_augs(im, rng, n_augs=4):
                Xf.append(extract_focus_48(cv2.resize(aug, (48, 48), cv2.INTER_NEAREST)))
                yn.append(cls_idx)
            cls_idx += 1
    else:
        lfw_ids = sorted(lfw.keys())
        rng.shuffle(lfw_ids)
        lfw_test_ids = lfw_ids[:30]
        for pid in lfw_ids[30:30 + max_lfw_ids]:
            for im in lfw[pid][:6]:
                crop = im[58:190, 59:191]
                Xf.append(extract_focus_48(cv2.resize(crop, (48, 48), cv2.INTER_NEAREST)))
                yn.append(cls_idx)
                side = int(rng.integers(112, 152))
                cx, cy = 125 + int(rng.integers(-12, 13)), 124 + int(rng.integers(-12, 13))
                x0, y0 = max(0, min(250 - side, cx - side // 2)), max(0, min(250 - side, cy - side // 2))
                c_im = im[y0:y0 + side, x0:x0 + side]
                if rng.random() < 0.5:
                    c_im = cv2.flip(c_im, 1)
                Xf.append(extract_focus_48(cv2.resize(c_im, (48, 48), cv2.INTER_NEAREST)))
                yn.append(cls_idx)
            cls_idx += 1

    for pid in oliv_neg_ids:
        for im in oliv[pid]:
            Xf.append(extract_focus_48(cv2.resize(im, (48, 48), cv2.INTER_NEAREST)))
            yn.append(cls_idx)
            for _ in range(3):
                bg = np.full((120, 120), int(rng.integers(165, 240)), dtype=np.uint8) if rng.random() < 0.7 else cv2.resize(bgs[int(rng.integers(0, len(bgs)))], (120, 120))
                bg[20:100, 20:100] = cv2.resize(im, (80, 80))
                side = int(rng.integers(74, 98))
                cx, cy = 60 + int(rng.integers(-8, 9)), 60 + int(rng.integers(-8, 9))
                x0, y0 = max(0, min(120 - side, cx - side // 2)), max(0, min(120 - side, cy - side // 2))
                c_im = bg[y0:y0 + side, x0:x0 + side]
                Xf.append(extract_focus_48(cv2.resize(c_im, (48, 48), cv2.INTER_NEAREST)))
                yn.append(cls_idx)
        cls_idx += 1

    return (
        np.asarray(Xf), np.asarray(yn, dtype=np.int32),
        oliv, lfw, lfw_test_ids, oliv_ids[:15], bgs, ea_strangers,
    )


def _load_current_fh_v22():
    txt = (PIC / "f.h").read_text()
    bf = np.array([int(x) for x in re.findall(r"-?\d+", re.search(r"B_EMB\[24\]\s*=\s*\{([^}]*)\}", txt).group(1))], dtype=np.int32)
    m_w = re.search(r"W_EMB_T\[(\d+)\]\[24\]\s*=\s*\{(.*?)\};", txt, re.S)
    in_dim = int(m_w.group(1))
    wf = np.array([int(x) for x in re.findall(r"-?\d+", m_w.group(2))], dtype=np.int8).reshape(in_dim, 24)
    w2 = b2 = None
    w2_skip = 0
    m_skip = re.search(r"#define\s+W2_SKIP\s+(-?\d+)", txt)
    m_b2 = re.search(r"B2_EMB\[24\]\s*=\s*\{([^}]*)\}", txt)
    m_w2 = re.search(r"W2_EMB\[24\]\[24\]\s*=\s*\{(.*?)\};", txt, re.S)
    if m_skip and m_b2 and m_w2:
        w2_skip = int(m_skip.group(1))
        b2 = np.array([int(x) for x in re.findall(r"-?\d+", m_b2.group(1))], dtype=np.int32)
        w2 = np.array([int(x) for x in re.findall(r"-?\d+", m_w2.group(1))], dtype=np.int8).reshape(24, 24)
    return wf, bf, w2, b2, w2_skip


def _load_current_fh():
    wf, bf, _, _, _ = _load_current_fh_v22()
    return wf, bf


def run_benchmark():
    print("Loading datasets for v22 512d + 2.5D benchmark (zero Haar)...")
    Xf_neg, yn, oliv, lfw, lfw_test_ids, oliv_test_ids, bgs, ea_strangers = load_background_negatives()
    print(f"Negative pool: {len(yn)} samples across {int(yn.max()) + 1} identities")

    wf_cur, bf_cur = _load_current_fh()
    target_ids = oliv_test_ids[:5]
    scut_targets = ea_strangers[:10]
    scut_unseen_strangers = ea_strangers[10:80]

    Xf_tgt, yt = [], []
    haar_lib = None
    for ti, pid in enumerate(target_ids):
        enroll_scene = np.full((120, 120), 220, dtype=np.uint8)
        enroll_scene[20:100, 20:100] = cv2.resize(oliv[pid][0], (80, 80))
        roi128, _ = extract_face_roi_128(enroll_scene, haar_lib)
        for im48 in augment_oneshot_face(roi128, bgs, n_aug=100, seed=1000 + ti):
            Xf_tgt.append(extract_focus_48(im48))
            yt.append(ti)

    Xf_tgt = np.asarray(Xf_tgt)
    yt = np.asarray(yt, dtype=np.int32)

    def eval_model(wf, bf, label, four_view=False):
        gal_e, gal_y = [], []
        for ti, pid in enumerate(target_ids):
            wbg = np.full((120, 120), 230, dtype=np.uint8)
            wbg[20:100, 20:100] = cv2.resize(oliv[pid][0], (80, 80))
            roi128, _ = extract_face_roi_128(wbg, haar_lib)
            views = generate_4shot_id_views(roi128) if four_view else [cv2.resize(roi128, (48, 48), cv2.INTER_NEAREST)]
            for y48 in views:
                gal_e.append(pic18_embed(extract_focus_48(y48), wf, bf).astype(np.int32))
                gal_y.append(ti)
        G, Gy = np.asarray(gal_e), np.asarray(gal_y)

        def infer(y48, gal_mat=G, gal_lbl=Gy):
            ef = pic18_embed(extract_focus_48(y48), wf, bf).astype(np.int32)
            df = gal_mat @ ef
            of = np.argsort(-df)
            best_cf = int(gal_lbl[of[0]])
            sec_df = max([int(df[idx]) for idx in of if int(gal_lbl[idx]) != best_cf], default=0)
            pf = max(0, min(100, int(df[of[0]]) // 144))
            gf = (int(df[of[0]]) - sec_df) // 144
            pred_f = best_cf if (pf >= 56 and gf >= 5) else -1
            return best_cf, pred_f, pf

        ok_ep_r = ok_ep_o = tot_ep = 0
        ok_cb_r = ok_cb_o = tot_cb = 0
        same_sims = []
        for ti, pid in enumerate(target_ids):
            for j, im in enumerate(oliv[pid][1:], start=1):
                ep_scene = np.full((120, 120), 230, dtype=np.uint8)
                ep_scene[20:100, 20:100] = cv2.resize(im, (80, 80))
                ep_roi, _ = extract_face_roi_128(ep_scene, haar_lib)
                y48 = cv2.resize(ep_roi, (48, 48), cv2.INTER_NEAREST)
                raw_f, pred_f, pf = infer(y48)
                same_sims.append(pf)
                ok_ep_r += int(raw_f == ti)
                ok_ep_o += int(pred_f == ti)
                tot_ep += 1

                if j <= 5:
                    dbg = (cv2.resize(bgs[(ti * 11 + j) % len(bgs)], (120, 120)) * 0.45).astype(np.uint8)
                    dbg[20:100, 20:100] = cv2.resize(im, (80, 80))
                    roi128, _ = extract_face_roi_128(dbg, haar_lib)
                    c48 = cv2.resize(roi128, (48, 48), cv2.INTER_NEAREST)
                    raw_fc, pred_fc, _ = infer(c48)
                    ok_cb_r += int(raw_fc == ti)
                    ok_cb_o += int(pred_fc == ti)
                    tot_cb += 1

        sc_e, sc_y = [], []
        for ci, im in enumerate(scut_targets):
            views = generate_4shot_id_views(im) if four_view else [cv2.resize(im, (48, 48), cv2.INTER_NEAREST)]
            for v48 in views:
                sc_e.append(pic18_embed(extract_focus_48(v48), wf, bf).astype(np.int32))
                sc_y.append(ci)
        Gs, Gsy = np.asarray(sc_e), np.asarray(sc_y)
        sc_ok_r = sc_ok_o = sc_tot = 0
        sc_same = []
        probe_specs = [
            dict(yaw_deg=-10.0, pitch_deg=3.0, roll_deg=-3.0, light_xy=(0.65, -0.20), glare=0.0, gamma=1.05),
            dict(yaw_deg=10.0, pitch_deg=-3.0, roll_deg=3.0, light_xy=(-0.65, -0.25), glare=0.04, gamma=0.92),
            dict(yaw_deg=4.0, pitch_deg=7.0, roll_deg=0.0, light_xy=(0.1, -0.70), glare=0.06, gamma=0.88),
            dict(yaw_deg=-5.0, pitch_deg=-5.0, roll_deg=2.0, light_xy=(-0.4, 0.2), glare=0.0, gamma=1.15),
        ]
        for ci, im in enumerate(scut_targets):
            for sp in probe_specs:
                v128 = synth_face_25d_view(im, out_size=128, **sp)
                p48 = cv2.resize(v128, (48, 48), cv2.INTER_NEAREST)
                raw_f, pred_f, pf = infer(p48, gal_mat=Gs, gal_lbl=Gsy)
                sc_same.append(pf)
                sc_ok_r += int(raw_f == ci)
                sc_ok_o += int(pred_f == ci)
                sc_tot += 1

        # Honest same-domain SCUT-vs-SCUT East Asian Stranger FAR!
        ea_fa = 0
        ea_sims = []
        for im in scut_unseen_strangers:
            y48 = cv2.resize(im, (48, 48), cv2.INTER_NEAREST)
            _, pred_f, pf = infer(y48, gal_mat=Gs, gal_lbl=Gsy)
            ea_sims.append(pf)
            ea_fa += int(pred_f != -1)

        ea_gap = float(np.median(sc_same) - np.median(ea_sims)) if ea_sims else 0.0
        print(f"{label:28s} | EP={100*ok_ep_r/tot_ep:5.1f}% (OS={100*ok_ep_o/tot_ep:5.1f}%) | "
              f"CB={100*ok_cb_r/tot_cb:5.1f}% (OS={100*ok_cb_o/tot_cb:5.1f}%) | "
              f"SCUT-2.5D={100*sc_ok_r/sc_tot:5.1f}% (OS={100*sc_ok_o/sc_tot:5.1f}%) | "
              f"SCUT_FAR={100*ea_fa/max(1,len(ea_sims)):4.1f}% Gap={ea_gap:4.1f}")

    print("\n=== v22 512d Accuracy Benchmark (Olivetti 5-Target + Honest SCUT-vs-SCUT Open-Set) ===")
    eval_model(wf_cur, bf_cur, "Current v22 f.h (1-Shot)", four_view=False)
    eval_model(wf_cur, bf_cur, "Current v22 f.h (4-View)", four_view=True)
    for alpha_sb in (0.35, 0.50):
        wf_t, bf_t = fit_weighted_fisherface(Xf_neg, yn, Xf_tgt, yt, alpha_sb=alpha_sb, alpha_sw=0.20, reg=0.03)
        eval_model(wf_t, bf_t, f"Level-2 512d sb={alpha_sb:.2f} (1S)", four_view=False)
        eval_model(wf_t, bf_t, f"Level-2 512d sb={alpha_sb:.2f} (4V)", four_view=True)


def capture_photo(cls_id: int, label: str, cam_idx: int):
    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera #{cam_idx}")

    safe_label = re.sub(r"[^A-Za-z0-9_-]", "", label) or f"person{cls_id}"
    out_path = DEFAULT_DIR / f"{cls_id}_{safe_label}.png"
    print("Webcam opened: face forward cleanly, press SPACE to save 1-shot photo, ESC to cancel.")
    saved = False
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        vis = frame.copy()
        h, w = vis.shape[:2]
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        cv2.rectangle(vis, (x0, y0), (x0 + side, y0 + side), (72, 214, 156), 2)
        cv2.putText(vis, f"ID {cls_id} ({safe_label}) - SPACE: Capture | ESC: Quit",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (72, 214, 156), 2)
        cv2.imshow("PIC18 Level-2 One-Shot Capture", vis)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            break
        if key == 32:
            cv2.imwrite(str(out_path), frame[y0:y0 + side, x0:x0 + side])
            saved = True
            print(f"Saved 1-shot photo -> {out_path}")
            break
    cap.release()
    cv2.destroyAllWindows()
    if not saved:
        print("Capture cancelled.")


def finetune_from_dir(img_dir: Path, alpha_target=0.65, n_aug=100, do_build=False):
    img_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        print(f"No photos found in {img_dir}.")
        print("Run `--capture 0 --name alice` or put 1 photo per person (e.g. 0_alice.jpg, 1_bob.jpg) first.")
        return

    Xf_neg, yn, _, _, _, _, bgs, _ = load_background_negatives()
    Xf_tgt, yt = [], []
    for ti, p in enumerate(files):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        roi128, found = extract_face_roi_128(im, None)
        print(f"Target class {len(set(yt))}: {p.name} (crop={'OK' if found else 'center'})")
        for im48 in augment_oneshot_face(roi128, bgs, n_aug=n_aug, seed=4520 + ti):
            Xf_tgt.append(extract_focus_48(im48))
            yt.append(ti)

    if not Xf_tgt:
        raise RuntimeError("No valid readable images found.")

    Xf_tgt = np.asarray(Xf_tgt)
    yt = np.asarray(yt, dtype=np.int32)
    n_targets = len(set(yt.tolist()))
    print(f"Fitting Target-Focused v20 320d Fisherface ({n_targets} target(s) x{n_aug} + {int(yn.max())+1} neg classes, alpha_sb={alpha_target})...")
    wf_q, bf_q = fit_weighted_fisherface(Xf_neg, yn, Xf_tgt, yt, alpha_sb=alpha_target, alpha_sw=0.20, reg=0.03)

    out_fh = PIC / "f.h"
    export_fh_v20(out_fh, wf_q, bf_q)
    print(f"Exported Level-2 v20 320d weights -> {out_fh}")

    if do_build:
        cmd = [
            "make", "-C", str(PIC), "-f", "nbproject/Makefile-default.mk",
            "build/default/production/main.p1", "dist/default/production/face.X.production.hex",
        ]
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Level-2 PC-Side One-Shot Fine-Tuning for PIC18 v19")
    ap.add_argument("--capture", type=int, default=None, help="Capture 1 webcam photo for ID (0..9)")
    ap.add_argument("--name", type=str, default="user", help="Optional label for captured photo")
    ap.add_argument("--cam", type=int, default=0, help="Camera index for --capture")
    ap.add_argument("--benchmark", action="store_true", help="Run fair 1-shot benchmark on unseen Olivetti people")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="Directory with 1 photo per target person")
    ap.add_argument("--alpha", type=float, default=0.35, help="Target scatter weight (default 0.35)")
    ap.add_argument("--aug", type=int, default=100, help="Augmentations per 1-shot photo")
    ap.add_argument("--build", action="store_true", help="Rebuild face.X.production.hex after exporting f.h")
    args = ap.parse_args()

    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    if args.capture is not None:
        capture_photo(args.capture, args.name, args.cam)
    elif args.benchmark:
        run_benchmark()
    else:
        finetune_from_dir(args.dir, alpha_target=args.alpha, n_aug=args.aug, do_build=args.build)


if __name__ == "__main__":
    main()
