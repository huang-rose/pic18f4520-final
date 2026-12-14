"""
Comprehensive Architecture Sensitivity Analysis & Factorial Combination Sweep for PIC18F4520.
Sweeps:
  A. Spatial Grid (3x3, 4x4, 5x5, 6x6)
  B. Filter Pairs & Activation (4p CReLU, 6p CReLU, 8p Abs, 8p CReLU)
  C. Normalization (Global L2, Cell L2, Root-Cell L2 [RootSIFT isqrt])
  D. Embedding Dimension D (12, 16, 24, 32, 48) + EEPROM slot capacity
  E. LDA Regularization (0.005, 0.02, 0.05, 0.15, 0.40) & Domain Mix alpha (0.0 .. 1.0)
  F. Top Factorial Combination Grid ({32x32 d=1, 48x48 d=2} x {4x4, 5x5, 6x6} x {CellNorm, RootCell} x {D=16, 24, 32})
All evaluated strictly on UNSEEN LFW (50 people) + Olivetti (10 people) with exact PIC18 INT8 quantization.
"""
import math
import tarfile
from pathlib import Path
import cv2
import numpy as np
from retrain_v11 import load_olivetti, augment_face, DATASET_DIR
from bench_48x48_kernels import apply_8_edges

# Filter subsets (indices into apply_8_edges)
FILTER_SUBSETS = {
    "4p_crelu": ([0, 1, 4, 7], True),          # 8 ch
    "6p_crelu": ([0, 1, 2, 3, 4, 7], True),    # 12 ch
    "8p_abs":   (list(range(8)), False),       # 8 ch (unsigned |resp|)
    "8p_crelu": (list(range(8)), True),        # 16 ch (current)
}


def extract_grid(gray, res=48, dilation=2, grid=4, filt_key="8p_crelu"):
    p = (cv2.resize(gray, (res, res), interpolation=cv2.INTER_NEAREST) >> 1).astype(np.int32)
    d1, d2 = dilation, 2 * dilation
    N = res - d2
    a = p[0:N,     0:N];     b = p[0:N,     d1:N+d1]; c = p[0:N,     d2:N+d2]
    d = p[d1:N+d1, 0:N];     e = p[d1:N+d1, d1:N+d1]; f = p[d1:N+d1, d2:N+d2]
    g = p[d2:N+d2, 0:N];     h = p[d2:N+d2, d1:N+d1]; i = p[d2:N+d2, d2:N+d2]
    resp_all = apply_8_edges(a, b, c, d, e, f, g, h, i)
    idxs, crelu = FILTER_SUBSETS[filt_key]
    r = resp_all[:, :, idxs]

    H, W, C0 = r.shape
    hg, wg = (H // grid) * grid, (W // grid) * grid
    y0, x0 = (H - hg) // 2, (W - wg) // 2
    r = r[y0:y0 + hg, x0:x0 + wg, :]
    cell_area = (hg // grid) * (wg // grid)
    shift = max(4, int(round(math.log2(max(1, cell_area * 3.5)))))

    if crelu:
        ch = np.empty((hg, wg, C0 * 2), dtype=np.int32)
        ch[:, :, 0::2] = np.maximum(r, 0)
        ch[:, :, 1::2] = np.maximum(-r, 0)
    else:
        ch = np.abs(r)

    pool = ch.reshape(grid, hg // grid, grid, wg // grid, ch.shape[-1]).sum(axis=(1, 3)) >> shift
    return np.clip(pool, 0, 127).reshape(-1).astype(np.int32)


def normalize_feat(v, n_cells, mode="cell"):
    if mode == "global":
        return v
    ch = len(v) // n_cells
    c = v.reshape(n_cells, ch).astype(np.int64)
    if mode == "root_cell":
        # Integer sqrt per channel (RootSIFT-style, PIC18 already has isqrt32!)
        c = np.floor(np.sqrt(np.maximum(0, c * 16))).astype(np.int64)
    out = np.empty_like(c, dtype=np.int32)
    for i in range(n_cells):
        n = max(1, math.isqrt(int(np.dot(c[i], c[i]))))
        out[i] = np.clip((c[i] * 64) // n, 0, 127)
    return out.reshape(-1)


def fit_lda_general(Xl, yl, Xo, yo, dims=24, alpha=0.35, reg=0.025):
    F = Xl.shape[1]
    def scatter(X, y):
        Xf = X.astype(np.float64)
        Xf /= np.maximum(1e-8, np.linalg.norm(Xf, axis=1, keepdims=True))
        mu = Xf.mean(0)
        Xc = Xf - mu
        Sw = np.zeros((F, F)); Sb = np.zeros((F, F))
        for k in range(int(y.max()) + 1):
            Xk = Xc[y == k]
            if len(Xk) == 0: continue
            mk = Xk.mean(0); d = Xk - mk
            Sw += d.T @ d; Sb += len(Xk) * np.outer(mk, mk)
        return mu, Sw / len(Xc), Sb / len(Xc)

    if alpha <= 0.0:
        mu, Sw, Sb = scatter(Xl, yl)
    elif alpha >= 1.0:
        mu, Sw, Sb = scatter(Xo, yo)
    else:
        mu_l, Sw_l, Sb_l = scatter(Xl, yl)
        mu_o, Sw_o, Sb_o = scatter(Xo, yo)
        Sw = (1 - alpha) * Sw_l + alpha * Sw_o
        Sb = (1 - alpha) * Sb_l + alpha * Sb_o
        mu = (1 - alpha) * mu_l + alpha * mu_o

    Sw_reg = Sw + reg * np.trace(Sw) / float(F) * np.eye(F)
    L = np.linalg.cholesky(Sw_reg)
    Linv = np.linalg.inv(L)
    _, vecs = np.linalg.eigh(Linv @ Sb @ Linv.T)
    W = Linv.T @ vecs[:, -dims:][:, ::-1]
    W /= np.maximum(1e-8, np.linalg.norm(W, axis=0, keepdims=True))
    wq = np.clip(np.rint(W * 127.0 / np.abs(W).max()), -127, 127).astype(np.int8)
    bq = np.rint(256.0 * (mu @ wq.astype(np.float64))).astype(np.int32)
    return wq, bq


def eval_eer(by_id_feats, w_int8, b_int32):
    w64 = w_int8.astype(np.int64); b64 = b_int32.astype(np.int64)
    embs = {}
    for pid, vs in by_id_feats.items():
        if len(vs) < 4: continue
        arr = []
        for v in vs:
            v64 = v.astype(np.int64)
            n = max(1, math.isqrt(int(np.dot(v64, v64))))
            proj = (v64 @ w64 - ((b64 * n) >> 8)) >> 4
            sh = 0
            ma = int(np.max(np.abs(proj)))
            while (ma >> sh) > 13000: sh += 1
            proj >>= sh
            nm = max(1, math.isqrt(int(np.dot(proj, proj))))
            arr.append(np.clip(np.trunc((proj * 120) / nm), -127, 127).astype(np.int32))
        embs[pid] = np.asarray(arr)

    same, diff = [], []
    ids = list(embs.keys())
    for i, k in enumerate(ids):
        E = embs[k]
        S = np.clip((E @ E.T) // 144, 0, 100)
        same.extend(S[np.triu_indices(len(E), 1)].tolist())
        for j in range(i + 1, len(ids)):
            diff.extend(np.clip((E @ embs[ids[j]].T) // 144, 0, 100).ravel().tolist())
    sa, da = np.asarray(same), np.asarray(diff)
    eer = min(0.5 * (float((sa < t).mean()) + float((da >= t).mean())) for t in range(5, 96))
    return round(eer * 100, 2), round(100.0 - eer * 100, 2), float(np.median(sa) - np.median(da))


def main():
    oliv = load_olivetti(DATASET_DIR / "olivettifaces.mat")
    lfw = {}
    with tarfile.open(DATASET_DIR / "lfw-funneled.tgz", "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        counts = {}
        for m in members:
            p = Path(m.name).parent.name; counts[p] = counts.get(p, 0) + 1
        valid = set(sorted([p for p, c in counts.items() if c >= 4], key=lambda p: -counts[p])[:500])
        for m in members:
            p = Path(m.name).parent.name
            if p not in valid: continue
            img = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None: lfw.setdefault("lfw_" + p, []).append(img[58:190, 59:191])

    rng = np.random.default_rng(4520)
    lfw_names = sorted(lfw.keys()); rng.shuffle(lfw_names)
    oliv_names = sorted(oliv.keys()); rng.shuffle(oliv_names)
    lfw_test_ids, lfw_tr_ids = lfw_names[:50], lfw_names[50:]
    oliv_test_ids, oliv_tr_ids = oliv_names[:10], oliv_names[10:]

    lfw_tr_imgs, lfw_tr_y = [], []
    for ci, k in enumerate(lfw_tr_ids):
        for im in lfw[k]:
            lfw_tr_imgs.append(im); lfw_tr_y.append(ci)
            for _ in range(2):
                lfw_tr_imgs.append(augment_face(im, rng)); lfw_tr_y.append(ci)
    oliv_tr_imgs, oliv_tr_y = [], []
    for ci, k in enumerate(oliv_tr_ids):
        for im in oliv[k]:
            oliv_tr_imgs.append(im); oliv_tr_y.append(ci)
            for _ in range(5):
                oliv_tr_imgs.append(augment_face(im, rng)); oliv_tr_y.append(ci)
    yl = np.asarray(lfw_tr_y, np.int32)
    yo = np.asarray(oliv_tr_y, np.int32)

    cache = {}
    def get_data(res, dil, grid, filt_key, norm_mode):
        key = (res, dil, grid, filt_key, norm_mode)
        if key not in cache:
            raw_key = (res, dil, grid, filt_key, "global")
            if raw_key not in cache:
                Xl_raw = np.asarray([extract_grid(im, res, dil, grid, filt_key) for im in lfw_tr_imgs], np.int32)
                Xo_raw = np.asarray([extract_grid(im, res, dil, grid, filt_key) for im in oliv_tr_imgs], np.int32)
                lt_raw = {pid: [extract_grid(im, res, dil, grid, filt_key) for im in lfw[pid]] for pid in lfw_test_ids}
                ot_raw = {pid: [extract_grid(im, res, dil, grid, filt_key) for im in oliv[pid]] for pid in oliv_test_ids}
                cache[raw_key] = (Xl_raw, Xo_raw, lt_raw, ot_raw)
            Xl_r, Xo_r, lt_r, ot_r = cache[raw_key]
            if norm_mode == "global":
                return Xl_r, Xo_r, lt_r, ot_r
            nc = grid * grid
            Xl = np.asarray([normalize_feat(v, nc, norm_mode) for v in Xl_r], np.int32)
            Xo = np.asarray([normalize_feat(v, nc, norm_mode) for v in Xo_r], np.int32)
            lt = {pid: [normalize_feat(v, nc, norm_mode) for v in vs] for pid, vs in lt_r.items()}
            ot = {pid: [normalize_feat(v, nc, norm_mode) for v in vs] for pid, vs in ot_r.items()}
            cache[key] = (Xl, Xo, lt, ot)
        return cache[key]

    def run_case(label, res=48, dil=2, grid=4, filt="8p_crelu", norm="cell", dims=24, alpha=0.35, reg=0.025):
        Xl, Xo, lt, ot = get_data(res, dil, grid, filt, norm)
        w, b = fit_lda_general(Xl, yl, Xo, yo, dims=dims, alpha=alpha, reg=reg)
        le, la, lg = eval_eer(lt, w, b)
        oe, oa, og = eval_eer(ot, w, b)
        flash_w = Xl.shape[1] * dims + dims * 4
        slots = 254 // (1 + dims)
        print(f"{label:32s} | W={flash_w:5d}B slots={slots:2d} | LFW={la:5.2f}% (EER {le:5.2f}% gap {lg:4.1f}) | OLIV={oa:5.2f}% (EER {oe:5.2f}% gap {og:4.1f})", flush=True)
        return (label, flash_w, slots, le, la, lg, oe, oa, og)

    print("=== [A] Spatial Grid Sensitivity (48x48 d=2, 8p_crelu, cell, D=24) ===")
    for g in (3, 4, 5, 6):
        run_case(f"grid={g}x{g} (in={g*g*16})", grid=g)

    print("\n=== [B] Filter Pairs & Activation (48x48 d=2, 4x4, cell, D=24) ===")
    for fk in ("4p_crelu", "6p_crelu", "8p_abs", "8p_crelu"):
        run_case(f"filt={fk}", filt=fk)

    print("\n=== [C] Normalization Sensitivity (48x48 d=2, 4x4, 8p_crelu, D=24) ===")
    for nm in ("global", "cell", "root_cell"):
        run_case(f"norm={nm}", norm=nm)

    print("\n=== [D] Embedding Dim D & EEPROM Slots (48x48 d=2, 4x4, cell) ===")
    for d in (12, 16, 24, 32, 48):
        run_case(f"dims={d}", dims=d)

    print("\n=== [E1] LDA Regularization reg (48x48 d=2, 4x4, cell, D=24) ===")
    for rg in (0.005, 0.02, 0.05, 0.15, 0.40):
        run_case(f"reg={rg}", reg=rg)

    print("\n=== [E2] Domain Mix alpha LFW<->OLIV (48x48 d=2, 4x4, cell, D=24) ===")
    for al in (0.0, 0.2, 0.35, 0.5, 1.0):
        run_case(f"alpha={al:.2f}", alpha=al)

    print("\n=== [F] Top Factorial Combinations (PIC18 Flash <= 16 KB) ===")
    top_rows = []
    for res, dil in [(32, 1), (48, 2)]:
        for g in (4, 5, 6):
            for nm in ("cell", "root_cell"):
                for d in (16, 24, 32):
                    w_bytes = g * g * 16 * d + d * 4
                    if w_bytes > 16000:
                        continue
                    r = run_case(f"{res} d{dil} {g}x{g} {nm[:4]} D{d}", res=res, dil=dil, grid=g, norm=nm, dims=d)
                    top_rows.append(r)

    print("\n=== TOP 5 COMBINATIONS BY AVERAGE EER (LFW + OLIV)/2 ===")
    top_rows.sort(key=lambda r: 0.5 * (r[3] + r[6]))
    for r in top_rows[:5]:
        avg_eer = 0.5 * (r[3] + r[6])
        print(f"  {r[0]:24s} | avgEER={avg_eer:5.2f}% | LFW={r[4]:5.2f}% | OLIV={r[7]:5.2f}% | W={r[1]:5d}B | slots={r[2]:2d}")


if __name__ == "__main__":
    main()
