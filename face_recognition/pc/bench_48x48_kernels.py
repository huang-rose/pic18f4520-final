"""
Local benchmark: direct 48x48 streaming pipeline with multiple convolution kernel sizes
(all using 8 paired edge filters -> CReLU 16 ch -> 4x4 pooling -> CellNorm -> Joint LDA 256->24,
exact PIC18 INT8 quantization, identical 6,144 B Flash budget).
Evaluated strictly on unseen LFW (50 people) + Olivetti (10 people).
"""
import math
import tarfile
from pathlib import Path
import cv2
import numpy as np
from retrain_v11 import load_olivetti, augment_face, eval_unseen, DATASET_DIR


def apply_8_edges(a, b, c, d, e, f, g, h, i):
    """Exact PIC18 8 fixed edge filters on 9 tap arrays (supports any dilation!)."""
    tot = a + b + c + d + e + f + g + h + i
    return np.stack([
        c - a + 2 * (f - d) + i - g,
        g + 2 * h + i - a - 2 * b - c,
        d - b + 2 * (g - c) + h - f,
        2 * (i - a) + h + f - b - d,
        9 * e - tot,
        3 * (b + e + h) - tot,
        3 * (d + e + f) - tot,
        c + g - a - i,
    ], axis=-1)


def pool_4x4_from_resp(resp, shift):
    """CReLU split (16 ch) + 4x4 spatial sum pooling + >> shift + clamp 0..127."""
    H, W, _ = resp.shape
    # Crop center to nearest multiple of 4
    h4, w4 = (H // 4) * 4, (W // 4) * 4
    y0, x0 = (H - h4) // 2, (W - w4) // 2
    r = resp[y0:y0 + h4, x0:x0 + w4, :]
    ch16 = np.empty((h4, w4, 16), dtype=np.int32)
    ch16[:, :, 0::2] = np.maximum(r, 0)
    ch16[:, :, 1::2] = np.maximum(-r, 0)
    pool = ch16.reshape(4, h4 // 4, 4, w4 // 4, 16).sum(axis=(1, 3)) >> shift
    return np.clip(pool, 0, 127).reshape(256).astype(np.int32)


def make_48_dilated_extractor(dilation=1, stride=1):
    """Direct 48x48 input (no 2x2 downsample) -> 3x3 conv with given dilation -> 4x4x16 pool."""
    # Receptive field = 2*dilation + 1 (d=1 -> 3x3, d=2 -> 5x5, d=3 -> 7x7, d=4 -> 9x9)
    # 48x48 -> valid size = 48 - 2*d; cell pixels ~ ((48-2d)/(4*stride))^2
    valid = (48 - 2 * dilation) // stride
    cell_area = (valid // 4) ** 2
    # Scale shift roughly as log2(cell_area * 3.5) so values sit cleanly in 0..127
    shift = max(5, int(round(math.log2(max(1, cell_area * 3.5)))))

    def extract(gray):
        p = (cv2.resize(gray, (48, 48), interpolation=cv2.INTER_NEAREST) >> 1).astype(np.int32)
        d1, d2 = dilation, 2 * dilation
        N = 48 - d2
        s = stride
        a = p[0:N:s,   0:N:s];   b = p[0:N:s,   d1:N+d1:s]; c = p[0:N:s,   d2:N+d2:s]
        d = p[d1:N+d1:s, 0:N:s]; e = p[d1:N+d1:s, d1:N+d1:s]; f = p[d1:N+d1:s, d2:N+d2:s]
        g = p[d2:N+d2:s, 0:N:s]; h = p[d2:N+d2:s, d1:N+d1:s]; i = p[d2:N+d2:s, d2:N+d2:s]
        resp = apply_8_edges(a, b, c, d, e, f, g, h, i)
        return pool_4x4_from_resp(resp, shift)

    return extract, shift


def extract_48_dense_5x5(gray):
    """Direct 48x48 -> 2x2 smoothed 5x5 equivalent (dense 5x5 Sobel/Laplacian/Bar kernels) -> 4x4x16."""
    p = (cv2.resize(gray, (48, 48), interpolation=cv2.INTER_NEAREST) >> 1).astype(np.int32)
    # Separable 3x3 box pre-smooth on 48x48 -> 46x46, then 3x3 edge -> effective dense 5x5!
    sm = (p[0:46, 0:46] + p[0:46, 1:47] + p[0:46, 2:48] +
          p[1:47, 0:46] + p[1:47, 1:47] + p[1:47, 2:48] +
          p[2:48, 0:46] + p[2:48, 1:47] + p[2:48, 2:48]) // 9
    N = 44
    a, b, c = sm[0:N, 0:N], sm[0:N, 1:N+1], sm[0:N, 2:N+2]
    d, e, f = sm[1:N+1, 0:N], sm[1:N+1, 1:N+1], sm[1:N+1, 2:N+2]
    g, h, i = sm[2:N+2, 0:N], sm[2:N+2, 1:N+1], sm[2:N+2, 2:N+2]
    resp = apply_8_edges(a, b, c, d, e, f, g, h, i)
    return pool_4x4_from_resp(resp, shift=8)


def extract_48_multiscale(gray):
    """Direct 48x48 -> 4 filters at 3x3 (d=1) + 4 filters at 7x7 (d=3) -> 4x4x16 (same 16 ch!)."""
    p = (cv2.resize(gray, (48, 48), interpolation=cv2.INTER_NEAREST) >> 1).astype(np.int32)
    # Align both to central 40x40 grid (rows/cols 4..43)
    # d=1 around center 4..43
    y, x = slice(4, 44), slice(4, 44)
    def sample(d):
        a = p[4-d:44-d, 4-d:44-d]; b = p[4-d:44-d, 4:44]; c = p[4-d:44-d, 4+d:44+d]
        dd = p[4:44, 4-d:44-d];    e = p[4:44, 4:44];     f = p[4:44, 4+d:44+d]
        g = p[4+d:44+d, 4-d:44-d]; h = p[4+d:44+d, 4:44]; i = p[4+d:44+d, 4+d:44+d]
        tot = a + b + c + dd + e + f + g + h + i
        return np.stack([
            c - a + 2 * (f - dd) + i - g,
            g + 2 * h + i - a - 2 * b - c,
            9 * e - tot,
            c + g - a - i,
        ], axis=-1)
    resp = np.concatenate([sample(1), sample(3)], axis=-1)  # (40, 40, 8)
    return pool_4x4_from_resp(resp, shift=8)


def main():
    from ablation_v12 import cell_norm_16, extract_22x22_pool, fit_joint_lda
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

    # Pre-generate augmented images ONCE so every kernel sees the exact same training images
    lfw_tr_imgs, lfw_tr_y = [], []
    for ci, k in enumerate(lfw_tr_ids):
        for im in lfw[k]:
            lfw_tr_imgs.append(im); lfw_tr_y.append(ci)
            for _ in range(3):
                lfw_tr_imgs.append(augment_face(im, rng)); lfw_tr_y.append(ci)
    oliv_tr_imgs, oliv_tr_y = [], []
    for ci, k in enumerate(oliv_tr_ids):
        for im in oliv[k]:
            oliv_tr_imgs.append(im); oliv_tr_y.append(ci)
            for _ in range(6):
                oliv_tr_imgs.append(augment_face(im, rng)); oliv_tr_y.append(ci)
    yl = np.asarray(lfw_tr_y, np.int32)
    yo = np.asarray(oliv_tr_y, np.int32)

    ex3, _ = make_48_dilated_extractor(dilation=1, stride=1)
    ex5d, _ = make_48_dilated_extractor(dilation=2, stride=1)
    ex7d, _ = make_48_dilated_extractor(dilation=3, stride=1)
    ex9d, _ = make_48_dilated_extractor(dilation=4, stride=1)
    ex5s2, _ = make_48_dilated_extractor(dilation=2, stride=2)

    configs = [
        ("24->22x22 3x3 (ref)",       extract_22x22_pool,     "576B frame"),
        ("48x48 direct 3x3 (d=1)",    ex3,                    "3-line 144B"),
        ("48x48 direct 5x5 (d=2)",    ex5d,                   "5-line 240B"),
        ("48x48 direct 5x5 (d=2,s=2)",ex5s2,                  "5-line 240B (4x faster)"),
        ("48x48 direct 5x5 (dense)",  extract_48_dense_5x5,   "5-line 240B"),
        ("48x48 direct 7x7 (d=3)",    ex7d,                   "7-line 336B"),
        ("48x48 direct 9x9 (d=4)",    ex9d,                   "9-line 432B"),
        ("48x48 multi (3x3 + 7x7)",   extract_48_multiscale,  "7-line 336B"),
    ]

    print(f"{'Config':28s} | {'RAM buf':23s} | {'LFW EER':>7s} {'gap':>5s} | {'OLIV EER':>8s} {'gap':>5s}")
    print("-" * 92)
    for name, fn, ram_note in configs:
        Xl = np.asarray([fn(im) for im in lfw_tr_imgs], np.int32)
        Xo = np.asarray([fn(im) for im in oliv_tr_imgs], np.int32)
        w, b = fit_joint_lda(Xl, yl, Xo, yo, cell_norm=True)
        lt = {k: [cell_norm_16(fn(im)) for im in lfw[k]] for k in lfw_test_ids}
        ot = {k: [cell_norm_16(fn(im)) for im in oliv[k]] for k in oliv_test_ids}
        rl = eval_unseen(lt, w, b, th=56, gap=6, trials=60)
        ro = eval_unseen(ot, w, b, th=56, gap=6, trials=60)
        print(f"{name:28s} | {ram_note:23s} | {rl['eer']:6.2f}% {rl['gap_med']:5.1f} | {ro['eer']:7.2f}% {ro['gap_med']:5.1f}")


if __name__ == "__main__":
    main()
