"""
Honest Ablation & Shortcut-Audit Benchmark for PIC18F4520 v22 (Zero Haar, Zero YuNet, Pure INTER_NEAREST).

Uses ONLY public datasets pointed to by `FACE_DATASET_DIR` (or `../dataset`):
  - SCUT-FBP5500 East Asian (700 train + 2.5D indoor augs, 20 unseen test)
  - Olivetti (25 train, 15 unseen test: Expr/Pose & CrossBG)
  - LFW (260 multi-shot identities + real indoor/outdoor background crops)
  - Extended Yale B (38 subjects, multi-illumination)

Produces 3 reproducible tables:
  1. Part 1: Feature Extractor Ablation (fixed LDA-24 linear projection)
  2. Part 2: Model Depth & Loss Ablation + Float32 vs PIC18 INT8 Quantization Loss
  3. Part 3: Background & Framing Shortcut Stress Test (Olivetti Orig vs Inner[8:40] vs CrossBG)
"""
import math
import tarfile
from pathlib import Path
import cv2
import numpy as np

from bench_48x48_kernels import apply_8_edges
from export_v19 import (
    OVAL44_MASK,
    _add_synth_glasses_48,
    _cell_norm_4x4,
    _shift_scale_48,
    extract_focus_48,
    load_scut_asian,
    make_light_indoor_augs,
    pic18_embed,
)
from retrain_v11 import DATASET_DIR, load_olivetti
from sensitivity_sweep import fit_lda_general


def to_y48_gray(im: np.ndarray) -> np.ndarray:
    """Pure centered square crop -> INTER_NEAREST 48x48."""
    h, w = im.shape[:2]
    s = min(h, w)
    sq = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(sq, (48, 48), interpolation=cv2.INTER_NEAREST)


def _dot_to_pct(dot: int) -> int:
    return min(100, int(dot) // 144) if dot > 0 else 0


def _roc_auc(pos_scores, neg_scores) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / max(1, len(pos) * len(neg))


# ---- Modular Feature Extractors for Part 1 Ablation ----
def feat_raw_pixels(y48):
    return (np.asarray(y48, dtype=np.uint8) >> 1).reshape(2304).astype(np.int32)


def _edges_4x4(y48, dilation=1, use_oval=False, use_cell_norm=False, cw_center=False):
    p = (np.asarray(y48, dtype=np.uint8) >> 1).astype(np.int32)
    if dilation == 2:
        resp = apply_8_edges(
            p[0:44, 0:44], p[0:44, 2:46], p[0:44, 4:48],
            p[2:46, 0:44], p[2:46, 2:46], p[2:46, 4:48],
            p[4:48, 0:44], p[4:48, 2:46], p[4:48, 4:48],
        )
    else:
        resp = apply_8_edges(
            p[1:45, 1:45], p[1:45, 2:46], p[1:45, 3:47],
            p[2:46, 1:45], p[2:46, 2:46], p[2:46, 3:47],
            p[3:47, 1:45], p[3:47, 2:46], p[3:47, 3:47],
        )
    ch = np.empty((44, 44, 16), dtype=np.int32)
    ch[:, :, 0::2] = np.maximum(resp, 0) >> 1
    ch[:, :, 1::2] = np.maximum(-resp, 0) >> 1
    if use_oval:
        ch *= OVAL44_MASK
    pool = np.clip(ch.reshape(4, 11, 4, 11, 16).sum(axis=(1, 3)) >> 7, 0, 127).astype(np.int64)
    cells = pool.reshape(16, 16)
    if not use_cell_norm:
        return cells.reshape(256).astype(np.int32)
    return _cell_norm_4x4(cells, cw_center=cw_center).reshape(256)


def feat_d1_raw(y48):
    return _edges_4x4(y48, dilation=1, use_oval=False, use_cell_norm=False, cw_center=False)


def feat_d2_raw(y48):
    return _edges_4x4(y48, dilation=2, use_oval=False, use_cell_norm=False, cw_center=False)


def feat_d2_oval(y48):
    return _edges_4x4(y48, dilation=2, use_oval=True, use_cell_norm=False, cw_center=False)


def feat_d2_oval_cn(y48):
    return _edges_4x4(y48, dilation=2, use_oval=True, use_cell_norm=True, cw_center=False)


def feat_d2_branch_a(y48):
    return _edges_4x4(y48, dilation=2, use_oval=True, use_cell_norm=True, cw_center=True)


def feat_v22_macro_lbp(y48):
    p = (np.asarray(y48, dtype=np.uint8) >> 1).astype(np.int32)
    a_part = feat_d2_branch_a(y48)
    c = p[2:46, 2:46]
    nbrs = (
        p[0:44, 0:44], p[0:44, 2:46], p[0:44, 4:48], p[2:46, 4:48],
        p[4:48, 4:48], p[4:48, 2:46], p[4:48, 0:44], p[2:46, 0:44],
    )
    ch_lbp = np.empty((44, 44, 16), dtype=np.int32)
    for k, nb in enumerate(nbrs):
        ge = (nb >= c)
        ch_lbp[:, :, 2 * k] = ge.astype(np.int32)
        ch_lbp[:, :, 2 * k + 1] = (~ge).astype(np.int32)
    ch_lbp *= OVAL44_MASK
    pool_lbp = ch_lbp.reshape(4, 11, 4, 11, 16).sum(axis=(1, 3)).astype(np.int64)
    out_lbp = _cell_norm_4x4(pool_lbp.reshape(16, 16), cw_center=False).reshape(256)
    return np.concatenate([a_part, out_lbp])


def feat_v22_dual_edge(y48):
    a_part = feat_d2_branch_a(y48)
    d1_part = _edges_4x4(y48, dilation=1, use_oval=True, use_cell_norm=False, cw_center=False)
    return np.concatenate([a_part, d1_part])


def train_resmlp_with_float(Xs, ys, X_real, y_real, epochs=35, lr=0.02, wd=2e-3, scale=14.0):
    """Same training as export_v19.train_resmlp_24, returning both Float32 and PIC18 INT8 weights."""
    w_lda, b_lda = fit_lda_general(Xs, ys, X_real, y_real, dims=24, alpha=0.50, reg=0.03)
    X_all = np.vstack([Xs.astype(np.float32), X_real.astype(np.float32)])
    y_all = np.concatenate([ys, y_real + int(ys.max()) + 1])
    Xn = X_all / np.maximum(1e-8, np.linalg.norm(X_all, axis=1, keepdims=True))
    n_cls = int(y_all.max()) + 1

    W1 = (w_lda.astype(np.float32) / 64.0).copy()
    b1 = (-b_lda.astype(np.float32) / (256.0 * 64.0)).copy()
    rng = np.random.default_rng(42)
    W2 = np.eye(24, dtype=np.float32) * 0.6 + rng.normal(0, 0.08, (24, 24)).astype(np.float32)
    b2 = np.zeros(24, dtype=np.float32)
    Wc = rng.normal(0, 0.1, (24, n_cls)).astype(np.float32)

    params = [W1, b1, W2, b2, Wc]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    t_step = 0
    bsz = 192
    N = len(Xn)
    for ep in range(epochs):
        perm = rng.permutation(N)
        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        for st in range(0, N, bsz):
            idx = perm[st:st + bsz]
            xb, yb = Xn[idx], y_all[idx]
            z1 = xb @ W1 + b1
            h1 = np.maximum(0.0, z1)
            emb_raw = h1 @ W2 + b2 + z1
            enorm = np.maximum(1e-6, np.linalg.norm(emb_raw, axis=1, keepdims=True))
            emb = emb_raw / enorm
            wcn_norm = np.maximum(1e-6, np.linalg.norm(Wc, axis=0, keepdims=True))
            wcn = Wc / wcn_norm
            logits = scale * (emb @ wcn)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            dlog = probs
            dlog[np.arange(len(yb)), yb] -= 1.0
            dlog /= len(yb)
            dWc = scale * (emb.T @ dlog) / wcn_norm
            demb = scale * (dlog @ wcn.T)
            dz2 = (demb - emb * np.sum(demb * emb, axis=1, keepdims=True)) / enorm
            dW2 = h1.T @ dz2 + wd * W2
            db2 = dz2.sum(axis=0)
            dz1 = (dz2 @ W2.T) * (z1 > 0) + dz2
            dW1 = xb.T @ dz1 + wd * W1
            db1 = dz1.sum(axis=0)
            grads = [dW1, db1, dW2, db2, dWc + wd * Wc]
            t_step += 1
            for pi in range(len(params)):
                m_st[pi] = 0.9 * m_st[pi] + 0.1 * grads[pi]
                v_st[pi] = 0.999 * v_st[pi] + 0.001 * (grads[pi] ** 2)
                mh = m_st[pi] / (1.0 - 0.9 ** t_step)
                vh = v_st[pi] / (1.0 - 0.999 ** t_step)
                params[pi] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)

    s1 = 127.0 / max(1e-6, float(np.abs(W1).max()))
    w1_q = np.clip(np.rint(W1 * s1), -127, 127).astype(np.int8)
    b1_q = np.rint(-b1 * s1 * 256.0).astype(np.int32)
    s2 = 127.0 / max(1e-6, float(np.abs(W2).max()))
    w2_q = np.clip(np.rint(W2 * s2), -127, 127).astype(np.int8)
    w2_skip = int(round(s2))
    b2_q = np.rint(b2 * s1 * s2 * 16.0).astype(np.int32)
    return (W1, b1, W2, b2), (w1_q, b1_q, w2_q, b2_q, w2_skip)


def eval_splits(enroll_pr_sets, embed_fn):
    """Evaluate Closed-Set Top-1 + Same-vs-Different ROC-AUC across datasets."""
    res = {}
    for name, (en_list, pr_list) in enroll_pr_sets.items():
        e_en = np.asarray([embed_fn(im).astype(np.float64) for _, im in en_list])
        y_en = np.asarray([cid for cid, _ in en_list])
        ok = tot = 0
        pos_s, neg_s = [], []
        for cid, im in pr_list:
            ef = embed_fn(im).astype(np.float64)
            dots = e_en @ ef
            pred = int(y_en[int(np.argmax(dots))])
            ok += int(pred == cid)
            tot += 1
            pos_s.append(float(dots[y_en == cid].max()))
            neg_s.extend(dots[y_en != cid].tolist())
        res[name] = (100.0 * ok / max(1, tot), _roc_auc(pos_s, neg_s))
    return res


def main():
    assert DATASET_DIR.exists(), f"Dataset dir not found: {DATASET_DIR} (set FACE_DATASET_DIR)"
    oliv = load_olivetti(DATASET_DIR / "olivettifaces.mat")
    scut_imgs = load_scut_asian(DATASET_DIR / "scut_asian", max_imgs=800)
    assert len(scut_imgs) >= 300, "SCUT East Asian dataset required in FACE_DATASET_DIR/scut_asian"

    with tarfile.open(DATASET_DIR / "lfw-funneled.tgz", "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        counts = {}
        for m in members:
            p = Path(m.name).parent.name
            counts[p] = counts.get(p, 0) + 1
        valid_260 = set(sorted([p for p, c in counts.items() if c >= 4], key=lambda p: -counts[p])[:260])
        lfw_multi = {}
        bgs = []
        for m in members:
            p = Path(m.name).parent.name
            if p not in valid_260:
                continue
            im = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if len(lfw_multi.get(p, [])) < 10:
                lfw_multi.setdefault(p, []).append(im)
            if len(bgs) < 250:
                bgs.append(im[0:80, 0:80])
                bgs.append(im[170:250, 170:250])

    rng = np.random.default_rng(4520)
    scut_test, scut_tr = scut_imgs[:100], scut_imgs[100:]
    oliv_ids = sorted(oliv.keys())
    oliv_test_ids, oliv_tr_ids = oliv_ids[:15], oliv_ids[15:]

    print("Caching INTER_NEAREST 48x48 training & evaluation images once...")
    imgs_l, yl = [], []
    for ci, im in enumerate(scut_tr):
        imgs_l.append(to_y48_gray(im))
        yl.append(ci)
        for j, aug in enumerate(make_light_indoor_augs(im, rng, n_augs=4)):
            a = cv2.resize(aug, (48, 48), interpolation=cv2.INTER_NEAREST)
            v = _shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05))
            v = np.clip((v.astype(np.float32) - 128.0) * rng.uniform(0.75, 1.18) + 128.0 + rng.uniform(-12.0, 12.0), 0, 255).astype(np.uint8)
            if j >= 2:
                v = _add_synth_glasses_48(v, rng)
            imgs_l.append(v)
            yl.append(ci)

    imgs_o, yo = [], []
    real_cid = 0
    for pid in oliv_tr_ids:
        for im in oliv[pid]:
            a = to_y48_gray(im)
            imgs_o.append(a); yo.append(real_cid)
            imgs_o.append(_shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05)))
            yo.append(real_cid)
        real_cid += 1

    for pid in sorted(lfw_multi.keys()):
        if len(lfw_multi[pid]) < 4:
            continue
        for im in lfw_multi[pid]:
            a = to_y48_gray(im[58:190, 59:191])
            imgs_o.append(a); yo.append(real_cid)
            imgs_o.append(_shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05)))
            yo.append(real_cid)
        real_cid += 1

    yaleb_dir = DATASET_DIR / "yaleb"
    if yaleb_dir.exists():
        yaleb_people = {}
        for p in sorted(yaleb_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pgm", ".png", ".jpg"} and "ambient" not in p.name.lower() and "__MACOSX" not in str(p):
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is not None and im.std() >= 3.0:
                    yaleb_people.setdefault(p.parent.name, []).append(im)
        for k in sorted(yaleb_people.keys()):
            imgs = yaleb_people[k]
            step = max(1, len(imgs) // 14)
            for im in imgs[::step][:14]:
                a = to_y48_gray(im)
                imgs_o.append(a); yo.append(real_cid)
                imgs_o.append(_shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05)))
                yo.append(real_cid)
            real_cid += 1

    yl = np.asarray(yl, np.int32)
    yo = np.asarray(yo, np.int32)

    scut_en = [(ci, to_y48_gray(im)) for ci, im in enumerate(scut_test[:20])]
    scut_pr = []
    for ci, im in enumerate(scut_test[:20]):
        for aug in make_light_indoor_augs(im, rng, n_augs=3):
            scut_pr.append((ci, cv2.resize(aug, (48, 48), interpolation=cv2.INTER_NEAREST)))

    enroll_ep, probe_ep = [], []
    enroll_cb, probe_cb = [], []
    for ci, pid in enumerate(oliv_test_ids):
        imgs = oliv[pid]
        enroll_ep.append((ci, to_y48_gray(imgs[0])))
        for im in imgs[1:]:
            probe_ep.append((ci, to_y48_gray(im)))
        w_bg = np.full((120, 120), 230, dtype=np.uint8)
        w_bg[20:100, 20:100] = cv2.resize(imgs[0], (80, 80))
        enroll_cb.append((ci, cv2.resize(w_bg[12:108, 12:108], (48, 48), cv2.INTER_NEAREST)))
        for j, im in enumerate(imgs[1:6]):
            bg = (cv2.resize(bgs[(ci * 7 + j) % len(bgs)], (120, 120)) * 0.45).astype(np.uint8)
            bg[20:100, 20:100] = cv2.resize(im, (80, 80))
            probe_cb.append((ci, cv2.resize(bg[12:108, 12:108], (48, 48), cv2.INTER_NEAREST)))

    eval_sets = {
        "SCUT-20": (scut_en, scut_pr),
        "OlivEP": (enroll_ep, probe_ep),
        "OlivCB": (enroll_cb, probe_cb),
    }

    # =========================================================================
    # PART 1: Feature Extractor Ablation (fixed LDA-24)
    # =========================================================================
    print("\n" + "=" * 86)
    print("PART 1: Feature Extractor Ablation (Fixed Layer-1 LDA-24, Zero YuNet, INTER_NEAREST)")
    print("=" * 86)
    print(f"  {'Feature Config':32s} | {'Dim':>4s} | {'SCUT-20 Top1 (AUC)':>18s} | {'OlivEP Top1 (AUC)':>18s} | {'OlivCB Top1 (AUC)':>18s}")
    print("  " + "-" * 32 + "-+------+--------------------+--------------------+-------------------")

    feat_configs = [
        ("Raw 48x48 pixels", feat_raw_pixels),
        ("3x3 d=1 Edges 4x4 (plain)", feat_d1_raw),
        ("5x5 d=2 Edges 4x4 (plain)", feat_d2_raw),
        ("5x5 d=2 + OvalMask", feat_d2_oval),
        ("5x5 d=2 + Oval + CellNorm", feat_d2_oval_cn),
        ("Branch A (d=2 + CW 2x2)", feat_d2_branch_a),
        ("v22 512d (BranchA + 3x3 LBP)", extract_focus_48),
        ("Alt 512d (BranchA + d=2 LBP)", feat_v22_macro_lbp),
        ("Alt 512d (BranchA + d=1 Edge)", feat_v22_dual_edge),
    ]

    v22_cache = None
    for name, fn in feat_configs:
        Xl = np.asarray([fn(im) for im in imgs_l])
        Xo = np.asarray([fn(im) for im in imgs_o])
        w_lda, b_lda = fit_lda_general(Xl, yl, Xo, yo, dims=24, alpha=0.50, reg=0.03)
        res = eval_splits(eval_sets, lambda im, f=fn, w=w_lda, b=b_lda: pic18_embed(f(im), w, b))
        s20, oep, ocb = res["SCUT-20"], res["OlivEP"], res["OlivCB"]
        print(f"  {name:32s} | {Xl.shape[1]:4d} |  {s20[0]:5.1f}% ({s20[1]:.3f})    |  {oep[0]:5.1f}% ({oep[1]:.3f})    |  {ocb[0]:5.1f}% ({ocb[1]:.3f})")
        if fn is extract_focus_48:
            v22_cache = (Xl, Xo, w_lda, b_lda)

    # =========================================================================
    # PART 2: Depth & Loss + Float32 vs PIC18 INT8 Quantization Loss (512d)
    # =========================================================================
    print("\n" + "=" * 86)
    print("PART 2: Depth, Cosine-Softmax & INT8 Quantization Loss (Fixed 512d Features)")
    print("=" * 86)
    print(f"  {'Head Variant':32s} | {'SCUT-20 Top1 (AUC)':>18s} | {'OlivEP Top1 (AUC)':>18s} | {'OlivCB Top1 (AUC)':>18s}")
    print("  " + "-" * 32 + "-+--------------------+--------------------+-------------------")

    Xl_512, Xo_512, w_lda_512, b_lda_512 = v22_cache
    res_lda = eval_splits(eval_sets, lambda im: pic18_embed(extract_focus_48(im), w_lda_512, b_lda_512))
    (W1_f, b1_f, W2_f, b2_f), (wq, bq, w2q, b2q, w2s) = train_resmlp_with_float(Xl_512, yl, Xo_512, yo)

    def embed_float32(im):
        v = extract_focus_48(im).astype(np.float64)
        vn = v / max(1e-8, float(np.linalg.norm(v)))
        z1 = vn @ W1_f + b1_f
        h1 = np.maximum(0.0, z1)
        out = h1 @ W2_f + b2_f + z1
        return out / max(1e-8, float(np.linalg.norm(out)))

    res_f32 = eval_splits(eval_sets, embed_float32)
    res_i8 = eval_splits(eval_sets, lambda im: pic18_embed(extract_focus_48(im), wq, bq, w2q, b2q, w2s))

    for label, res in [
        ("Layer-1 Linear LDA-24 (INT8)", res_lda),
        ("2-Layer ResMLP (Float32)", res_f32),
        ("2-Layer ResMLP (PIC18 INT8)", res_i8),
    ]:
        s20, oep, ocb = res["SCUT-20"], res["OlivEP"], res["OlivCB"]
        print(f"  {label:32s} |  {s20[0]:5.1f}% ({s20[1]:.3f})    |  {oep[0]:5.1f}% ({oep[1]:.3f})    |  {ocb[0]:5.1f}% ({ocb[1]:.3f})")

    # =========================================================================
    # PART 3: Background & Framing Shortcut Stress Test (Olivetti-15 Unseen)
    # =========================================================================
    print("\n" + "=" * 86)
    print("PART 3: Background & Framing Shortcut Stress Test (Olivetti-15 Unseen)")
    print("=" * 86)

    def inner_box(im, bg_val=128):
        out = np.full_like(im, bg_val)
        out[8:40, 8:40] = im[8:40, 8:40]
        return out

    en_in128 = [(cid, inner_box(im, 128)) for cid, im in enroll_ep]
    pr_in128 = [(cid, inner_box(im, 128)) for cid, im in probe_ep]
    en_dk = [(cid, inner_box(im, 40)) for cid, im in enroll_ep]
    pr_lt = [(cid, inner_box(im, 220)) for cid, im in probe_ep]

    shortcut_sets = {
        "OlivEP Original": (enroll_ep, probe_ep),
        "Inner [8:40] Gray128": (en_in128, pr_in128),
        "BgInvert (40 vs 220)": (en_dk, pr_lt),
        "CrossBG (230 vs Real)": (enroll_cb, probe_cb),
    }

    r_l1 = eval_splits(shortcut_sets, lambda im: pic18_embed(extract_focus_48(im), w_lda_512, b_lda_512))
    r_l2 = eval_splits(shortcut_sets, lambda im: pic18_embed(extract_focus_48(im), wq, bq, w2q, b2q, w2s))
    print(f"  {'Framing / BG Condition':24s} | {'L1 LDA Top1 (AUC)':>18s} | {'v22 ResMLP Top1 (AUC)':>21s}")
    print("  " + "-" * 24 + "-+--------------------+----------------------")
    for k in shortcut_sets:
        a, b = r_l1[k], r_l2[k]
        print(f"  {k:24s} |  {a[0]:5.1f}% ({a[1]:.3f})    |   {b[0]:5.1f}% ({b[1]:.3f})")


if __name__ == "__main__":
    main()
