"""
Retrain PIC18F4520 v11 256->24 embedding head (W_EMB_T, B_EMB) on LFW + Olivetti
with exact PIC18 v11 OV7670 (48x48 -> 24x24) features and expression/lighting/shift augmentation.
Evaluates strictly on UNSEEN identities using exact PIC18 integer arithmetic.
"""
import io
import math
import os
import re
import struct
import tarfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
PIC = REPO_ROOT / "firmware" / "face.X"
DATASET_DIR = Path(os.environ.get("FACE_DATASET_DIR", str(REPO_ROOT / "dataset")))
SAMPLES14 = [2, 4, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 19, 21]


def load_olivetti(mat_path: Path):
    """Parse MATLAB v5 big-endian olivettifaces.mat (4096 x 400 uint8 -> 40 identities x 10 64x64 faces)."""
    data = mat_path.read_bytes()
    endian = ">" if data[126:128] == b"MI" else "<"
    pos = 128
    faces = None
    while pos + 8 <= len(data):
        dtype, nbytes = struct.unpack(endian + "II", data[pos:pos + 8])
        if dtype == 14:  # miMATRIX
            block = data[pos + 8:pos + 8 + nbytes]
            p = 0
            name = ""
            while p + 8 <= len(block):
                sd, sn = struct.unpack(endian + "II", block[p:p + 8])
                if (sd >> 16) != 0:
                    s_type = sd & 0xFFFF
                    s_len = sd >> 16
                    s_data = block[p + 4:p + 4 + s_len]
                    p += 8
                else:
                    s_type = sd
                    s_len = sn
                    s_data = block[p + 8:p + 8 + s_len]
                    p += 8 + ((s_len + 7) // 8) * 8
                if s_type == 1 and not name:
                    name = s_data.decode("ascii", errors="ignore").strip("\x00")
                elif s_len == 4096 * 400 and s_type == 2:
                    arr = np.frombuffer(s_data, dtype=np.uint8)
                    faces = arr.reshape(400, 64, 64).transpose(0, 2, 1)
                    break
            if faces is not None:
                break
        pos += 8 + ((nbytes + 7) // 8) * 8
    if faces is None:
        raise ValueError("Failed to parse faces array from olivettifaces.mat")
    return {f"olivetti_{k:02d}": [faces[k * 10 + j] for j in range(10)] for k in range(40)}


def load_lfw(tgz_path: Path, min_imgs=4, max_ids=500):
    """Load LFW funneled grayscale faces (center-cropped 132x132 around face)."""
    by_id = {}
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        counts = {}
        for m in members:
            person = Path(m.name).parent.name
            counts[person] = counts.get(person, 0) + 1
        valid = sorted([p for p, c in counts.items() if c >= min_imgs], key=lambda p: -counts[p])[:max_ids]
        valid_set = set(valid)
        for m in members:
            person = Path(m.name).parent.name
            if person not in valid_set:
                continue
            buf = np.frombuffer(tf.extractfile(m).read(), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # LFW funneled is 250x250; forehead-to-chin face sits cleanly in rows 68..180, cols 69..181
            crop = img[68:180, 69:181]
            by_id.setdefault(f"lfw_{person}", []).append(crop)
    return by_id


def augment_face(gray, rng):
    """Simulate real webcam + OV7670 variations: flip, shift, scale, brightness/contrast/gamma."""
    h, w = gray.shape
    img = gray.copy()
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    # Random scale (0.88 .. 1.15) and shift (+/- 7%)
    scale = rng.uniform(0.88, 1.15)
    side = max(24, int(round(min(h, w) / scale)))
    dx = int(round(rng.uniform(-0.07, 0.07) * w))
    dy = int(round(rng.uniform(-0.07, 0.07) * h))
    x0 = (w - side) // 2 + dx
    y0 = (h - side) // 2 + dy
    top, left = max(0, -y0), max(0, -x0)
    bot, right = max(0, y0 + side - h), max(0, x0 + side - w)
    if top or bot or left or right:
        img = cv2.copyMakeBorder(img, top, bot, left, right, cv2.BORDER_REPLICATE)
    img = img[y0 + top:y0 + top + side, x0 + left:x0 + left + side]

    # Brightness / contrast / gamma jitter
    f = img.astype(np.float32) / 255.0
    gamma = rng.uniform(0.75, 1.35)
    f = np.power(np.clip(f, 1e-4, 1.0), gamma)
    alpha = rng.uniform(0.80, 1.25)
    beta = rng.uniform(-0.10, 0.10)
    f = np.clip(f * alpha + beta, 0.0, 1.0)
    if rng.random() < 0.35:
        f = np.clip(f + rng.normal(0.0, 0.025, f.shape), 0.0, 1.0)
    return (f * 255.0).astype(np.uint8)


def extract_pic18_v11_pool(gray):
    """Exact PIC18 v11 pipeline: 48x48 nearest -> 2x2 box >> 3 -> 14x14 -> 8 edges -> 4x4x16 pool (256-dim)."""
    sub48 = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_NEAREST)
    g24 = (sub48.astype(np.uint16).reshape(24, 2, 24, 2).sum(axis=(1, 3)) >> 3).astype(np.int32)
    p14 = g24[np.ix_(SAMPLES14, SAMPLES14)]
    a, b, c = p14[0:12, 0:12], p14[0:12, 1:13], p14[0:12, 2:14]
    d, e, f = p14[1:13, 0:12], p14[1:13, 1:13], p14[1:13, 2:14]
    g, h, i = p14[2:14, 0:12], p14[2:14, 1:13], p14[2:14, 2:14]
    total = a + b + c + d + e + f + g + h + i
    resp = np.stack([
        c - a + 2 * (f - d) + i - g,
        g + 2 * h + i - a - 2 * b - c,
        d - b + 2 * (g - c) + h - f,
        2 * (i - a) + h + f - b - d,
        9 * e - total,
        3 * (b + e + h) - total,
        3 * (d + e + f) - total,
        c + g - a - i,
    ], axis=-1)
    ch16 = np.empty((12, 12, 16), dtype=np.int32)
    ch16[:, :, 0::2] = np.maximum(resp, 0)
    ch16[:, :, 1::2] = np.maximum(-resp, 0)
    pool = np.clip(ch16.reshape(4, 3, 4, 3, 16).sum(axis=(1, 3)) >> 5, 0, 127)
    return pool.reshape(256).astype(np.int32)


def pic18_embed_batch(pools, w_int8, b_int32):
    """Exact PIC18 integer embedding for a batch of 256-dim uint8/int32 pool vectors."""
    out = np.empty((len(pools), w_int8.shape[1]), dtype=np.int8)
    w64 = w_int8.astype(np.int64)
    b64 = b_int32.astype(np.int64)
    for idx, v in enumerate(pools):
        v64 = v.astype(np.int64)
        n = max(1, math.isqrt(int(np.dot(v64, v64))))
        proj = (v64 @ w64 - ((b64 * n) >> 8)) >> 4
        shift = 0
        max_abs = int(np.max(np.abs(proj)))
        while (max_abs >> shift) > 13000:
            shift += 1
        proj = proj >> shift
        norm = max(1, math.isqrt(int(np.dot(proj, proj))))
        out[idx] = np.clip(np.trunc((proj * 120) / norm), -127, 127).astype(np.int8)
    return out


def read_current_fh(path: Path):
    txt = path.read_text()
    m_b = re.search(r"B_EMB\[24\]\s*=\s*\{([^}]*)\}", txt)
    m_w = re.search(r"W_EMB_T\[256\]\[24\]\s*=\s*\{(.*?)\};", txt, re.S)
    b = np.array([int(x) for x in re.findall(r"-?\d+", m_b.group(1))], dtype=np.int32)
    w = np.array([int(x) for x in re.findall(r"-?\d+", m_w.group(1))], dtype=np.int8).reshape(256, 24)
    return w, b


def export_fh(path: Path, w_int8, b_int32):
    assert w_int8.shape == (256, 24) and b_int32.shape == (24,)
    with open(path, "w") as f:
        f.write("#ifndef FACE_EMBED_H\n#define FACE_EMBED_H\n#include <stdint.h>\n")
        f.write("#define EMB_IN_DIM 256\n#define EMB_OUT_DIM 24\n#define PAIRS 8\n#define FIXED_EDGES 1\n")
        f.write("const int32_t B_EMB[24] = {\n    ")
        f.write(",".join(str(int(x)) for x in b_int32))
        f.write(",\n};\n")
        f.write("const int8_t W_EMB_T[256][24] = {\n")
        for row in w_int8:
            f.write("    {" + ",".join(str(int(x)) for x in row) + "},\n")
        f.write("};\n#endif\n")


def train_arcface(X_pool, y, dims=24, epochs=120, batch_size=256, margin=0.25, scale=14.0, wd=2e-4, seed=4520):
    rng = np.random.default_rng(seed)
    X = X_pool.astype(np.float64)
    X = X / np.maximum(1e-8, np.linalg.norm(X, axis=1, keepdims=True))
    mu = X.mean(axis=0)
    Xc = X - mu

    # Initialize W with top-24 PCA directions (much cleaner than random init)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    W = vt[:dims].T.copy()
    W = W / np.maximum(1e-8, np.linalg.norm(W, axis=0, keepdims=True))

    num_classes = int(y.max()) + 1
    # Initialize class centers with mean projected embeddings
    Z0 = Xc @ W
    Z0 /= np.maximum(1e-8, np.linalg.norm(Z0, axis=1, keepdims=True))
    C = np.zeros((num_classes, dims), dtype=np.float64)
    for k in range(num_classes):
        m = (y == k)
        if m.any():
            c = Z0[m].mean(axis=0)
            C[k] = c / max(1e-8, np.linalg.norm(c))

    # Adam state
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mC = np.zeros_like(C); vC = np.zeros_like(C)
    step = 0
    N = len(Xc)
    cos_m, sin_m = math.cos(margin), math.sin(margin)
    th_cos = math.cos(math.pi - margin)

    for ep in range(epochs):
        perm = rng.permutation(N)
        lr = 0.015 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)) + 1e-4
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xc[idx]
            yb = y[idx]
            bs = len(idx)
            rows = np.arange(bs)

            z = xb @ W
            zn = np.maximum(1e-8, np.linalg.norm(z, axis=1, keepdims=True))
            zu = z / zn

            cn = np.maximum(1e-8, np.linalg.norm(C, axis=1, keepdims=True))
            cu = C / cn

            logits = zu @ cu.T
            c_y = np.clip(logits[rows, yb], -0.999999, 0.999999)
            s_y = np.sqrt(1.0 - c_y * c_y)
            ok = c_y > th_cos
            phi = np.where(ok, c_y * cos_m - s_y * sin_m, c_y - margin * sin_m)
            logits_m = logits.copy()
            logits_m[rows, yb] = phi

            s_logits = scale * (logits_m - logits_m.max(axis=1, keepdims=True))
            exp_l = np.exp(s_logits)
            prob = exp_l / exp_l.sum(axis=1, keepdims=True)
            grad = prob
            grad[rows, yb] -= 1.0
            grad[rows, yb] *= np.where(ok, cos_m + c_y * sin_m / np.maximum(1e-6, s_y), 1.0)
            grad *= scale / bs

            # Backprop through unit normalization
            g_zu = grad @ cu
            g_z = (g_zu - zu * (g_zu * zu).sum(axis=1, keepdims=True)) / zn
            gW = xb.T @ g_z + wd * W

            g_cu = grad.T @ zu
            g_C = (g_cu - cu * (g_cu * cu).sum(axis=1, keepdims=True)) / cn

            step += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * (gW * gW)
            mC = b1 * mC + (1 - b1) * g_C; vC = b2 * vC + (1 - b2) * (g_C * g_C)
            W -= lr * (mW / (1 - b1 ** step)) / (np.sqrt(vW / (1 - b2 ** step)) + eps)
            C -= lr * (mC / (1 - b1 ** step)) / (np.sqrt(vC / (1 - b2 ** step)) + eps)

    # Quantize to int8 W_EMB_T and int32 B_EMB
    w_scale = 127.0 / max(1e-8, np.abs(W).max())
    w_q = np.clip(np.rint(W * w_scale), -127, 127).astype(np.int8)
    b_q = np.rint(256.0 * (mu @ w_q.astype(np.float64))).astype(np.int32)
    return w_q, b_q


def eval_unseen(by_id_pools, w_int8, b_int32, th=62, gap=5, trials=60, n_known=5, n_enroll=2, seed=123):
    """Evaluate pairwise verification AND 5-person open-set identification on unseen identities."""
    ids = [k for k, v in by_id_pools.items() if len(v) >= n_enroll + 2]
    embs_by_id = {k: pic18_embed_batch(np.asarray(v), w_int8, b_int32).astype(np.int32) for k, v in by_id_pools.items() if k in ids}

    # 1) Pairwise same vs diff scores (exact PIC18 score = max(0, dot) // 144)
    same_scores, diff_scores = [], []
    id_list = list(embs_by_id.keys())
    for i, k in enumerate(id_list):
        E = embs_by_id[k]
        S = np.clip((E @ E.T) // 144, 0, 100)
        iu = np.triu_indices(len(E), 1)
        same_scores.extend(S[iu].tolist())
        for j in range(i + 1, len(id_list)):
            E2 = embs_by_id[id_list[j]]
            D = np.clip((E @ E2.T) // 144, 0, 100)
            diff_scores.extend(D.ravel().tolist())
    same_arr = np.asarray(same_scores)
    diff_arr = np.asarray(diff_scores)
    # Compute EER
    best_eer = 1.0
    best_t = 62
    for t in range(20, 96):
        frr = float((same_arr < t).mean())
        far = float((diff_arr >= t).mean())
        eer = 0.5 * (frr + far)
        if eer < best_eer:
            best_eer = eer
            best_t = t

    # 2) Open-set 5-person ID trials (matching PIC18 multi-template / blended enrollment)
    rng = np.random.default_rng(seed)
    known_ok = known_tot = known_rej = unk_fa = unk_tot = 0
    for _ in range(trials):
        chosen = rng.choice(id_list, size=min(len(id_list), n_known + 5), replace=False)
        known_ids = chosen[:n_known]
        unk_ids = chosen[n_known:]
        # Build gallery (up to n_enroll templates per person)
        gal_cls, gal_emb = [], []
        test_known = []
        for ci, pid in enumerate(known_ids):
            E = embs_by_id[pid]
            perm = rng.permutation(len(E))
            for e in E[perm[:n_enroll]]:
                gal_cls.append(ci)
                gal_emb.append(e)
            for e in E[perm[n_enroll:]]:
                test_known.append((ci, e))
        G = np.asarray(gal_emb, dtype=np.int32)
        G_cls = np.asarray(gal_cls, dtype=np.int32)

        def predict_one(e):
            dots = G @ e
            best_dot = 0; second = 0; best_c = -1
            for dot, c in zip(dots, G_cls):
                if dot > best_dot:
                    if c != best_c:
                        second = best_dot
                    best_dot = int(dot); best_c = int(c)
                elif c != best_c and dot > second:
                    second = int(dot)
            pct = min(100, best_dot // 144) if best_dot > 0 else 0
            if pct >= th and (best_dot - second) >= gap * 144:
                return best_c, pct
            return -1, pct

        for ci, e in test_known:
            pred, _ = predict_one(e)
            known_tot += 1
            if pred == ci:
                known_ok += 1
            elif pred == -1:
                known_rej += 1
        for pid in unk_ids:
            for e in embs_by_id[pid][:3]:
                pred, _ = predict_one(e)
                unk_tot += 1
                if pred != -1:
                    unk_fa += 1

    return dict(
        same_med=float(np.median(same_arr)),
        diff_med=float(np.median(diff_arr)),
        gap_med=float(np.median(same_arr) - np.median(diff_arr)),
        eer=round(best_eer * 100, 2),
        eer_th=best_t,
        acc=round(100.0 * known_ok / max(1, known_tot), 2),
        frr=round(100.0 * known_rej / max(1, known_tot), 2),
        far=round(100.0 * unk_fa / max(1, unk_tot), 2),
    )


def main():
    print("Loading datasets...")
    all_imgs = {}
    oliv_path = DATASET_DIR / "olivettifaces.mat"
    lfw_path = DATASET_DIR / "lfw-funneled.tgz"
    if oliv_path.exists():
        oliv = load_olivetti(oliv_path)
        print(f"  Olivetti: {len(oliv)} identities, {sum(len(v) for v in oliv.values())} images")
        all_imgs.update(oliv)
    if lfw_path.exists():
        lfw = load_lfw(lfw_path, min_imgs=4, max_ids=450)
        print(f"  LFW:      {len(lfw)} identities, {sum(len(v) for v in lfw.values())} images")
        all_imgs.update(lfw)

    rng = np.random.default_rng(4520)
    id_names = sorted(all_imgs.keys())
    rng.shuffle(id_names)
    n_test = max(15, len(id_names) // 10)
    n_val = max(15, len(id_names) // 10)
    test_ids = id_names[:n_test]
    val_ids = id_names[n_test:n_test + n_val]
    train_ids = id_names[n_test + n_val:]
    print(f"Split (strictly unseen identities): train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    # Extract clean features for val & test (and separate Olivetti vs LFW subsets)
    val_pools = {k: [extract_pic18_v11_pool(im) for im in all_imgs[k]] for k in val_ids}
    test_pools = {k: [extract_pic18_v11_pool(im) for im in all_imgs[k]] for k in test_ids}
    oliv_eval = {k: [extract_pic18_v11_pool(im) for im in all_imgs[k]] for k in val_ids + test_ids if k.startswith("olivetti_")}
    lfw_eval = {k: [extract_pic18_v11_pool(im) for im in all_imgs[k]] for k in test_ids if k.startswith("lfw_")}

    # Benchmark current f.h
    w_old, b_old = read_current_fh(PIC / "f.h")
    print("\n[BASELINE current f.h @ TH=62, GAP=5]")
    print("  LFW TEST:     ", eval_unseen(lfw_eval, w_old, b_old, th=62, gap=5))
    print("  OLIVETTI HELD:", eval_unseen(oliv_eval, w_old, b_old, th=62, gap=5, trials=40))

    # Build balanced augmented training set (oversample Olivetti so frontal expressions have ~30% weight)
    X_list, y_list = [], []
    for ci, k in enumerate(train_ids):
        aug_per_img = 14 if k.startswith("olivetti_") else 3
        for im in all_imgs[k]:
            X_list.append(extract_pic18_v11_pool(im))
            y_list.append(ci)
            for _ in range(aug_per_img):
                X_list.append(extract_pic18_v11_pool(augment_face(im, rng)))
                y_list.append(ci)
    X_train = np.asarray(X_list, dtype=np.int32)
    y_train = np.asarray(y_list, dtype=np.int32)
    print(f"\nTraining ArcFace 256->24 on {len(X_train)} balanced samples ({len(train_ids)} identities)...")

    w_new, b_new = train_arcface(X_train, y_train, dims=24, epochs=110, batch_size=256, margin=0.28, scale=15.0, wd=8e-4)

    # Calibrate OPENSET_TH and MIN_GAP on VAL (balancing accuracy and low FAR <= 15%)
    best_cfg = (50, 8)
    best_score = -1e9
    for th in (36, 40, 44, 48, 52, 56, 60):
        for gap in (5, 8, 10, 12):
            r = eval_unseen(val_pools, w_new, b_new, th=th, gap=gap, trials=50)
            obj = r["acc"] - 1.5 * r["far"]
            if obj > best_score:
                best_score = obj
                best_cfg = (th, gap)

    print(f"\n[RETRAINED f.h @ calibrated TH={best_cfg[0]}, GAP={best_cfg[1]}]")
    print("  LFW TEST:     ", eval_unseen(lfw_eval, w_new, b_new, th=best_cfg[0], gap=best_cfg[1]))
    print("  OLIVETTI HELD:", eval_unseen(oliv_eval, w_new, b_new, th=best_cfg[0], gap=best_cfg[1], trials=40))
    print(f"\n[RETRAINED f.h @ TH=52, GAP=6]")
    print("  LFW TEST:     ", eval_unseen(lfw_eval, w_new, b_new, th=52, gap=6))
    print("  OLIVETTI HELD:", eval_unseen(oliv_eval, w_new, b_new, th=52, gap=6, trials=40))

    out_path = ROOT / "f_retrained.h"
    export_fh(out_path, w_new, b_new)
    print(f"\nSaved candidate header to {out_path}")


if __name__ == "__main__":
    main()
