"""
Train & export PIC18F4520 2-Layer LeNet-Tiny CNN (5.8 KB Flash, ~98.8% real MNIST INT8!):
  Input : 16x16 2-bit anti-aliased grayscale (0..3, 64 B packed RAM on PIC18)
  Conv1 : 3x3 valid (1 -> 8 ch, INT8, 72 B) + ReLU + 2x2 MaxPool -> 7x7x8 (392 B split RAM)
  Conv2 : 3x3 pad=1 (8 -> 24 ch, INT8, 1728 B) + ReLU + 2x2 MaxPool -> 3x3x24 = 216 (streamed!)
  Head  : [216 conv features + 4 topo scalars] -> 18 symbols (3960 B)
  Total : 5,878 B Flash!
"""
import math
import os
import time
from pathlib import Path
import cv2
import numpy as np

SYMBOLS = list("0123456789+-*/().=")
NUM_CLASSES = len(SYMBOLS)
ROOT_DIR = Path(__file__).resolve().parent.parent
PIC = ROOT_DIR / "firmware"
MNIST_PATH = Path(os.environ.get("MNIST_PATH", str(ROOT_DIR / "dataset/mnist.npz")))


def sample_poly(pts, n=12):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    diffs = np.diff(pts, axis=0)
    seglen = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = cum[-1]
    if total < 1e-5:
        return np.repeat(pts[:1], n, axis=0)
    ts = np.linspace(0.0, total, n)
    return np.stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])], axis=1)


def arc(cx, cy, rx, ry, a0_deg, a1_deg, n=14):
    ang = np.deg2rad(np.linspace(a0_deg, a1_deg, n))
    return np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1)


def generate_symbol_strokes(sym, rng):
    v = rng.random()
    if sym == "0":
        start = rng.uniform(-110, -70)
        return [arc(0.5, 0.5, rng.uniform(0.28, 0.42), 0.46, start, start + 360, 18)]
    elif sym == "1":
        if v < 0.7:
            return [sample_poly([(0.5 + rng.uniform(-0.06, 0.06), 0.05), (0.48, 0.95)], 10)]
        return [sample_poly([(0.32, 0.22), (0.52, 0.05), (0.50, 0.95)], 12)]
    elif sym == "2":
        top = arc(0.5, 0.28, 0.30, 0.23, -155, 25, 10)
        return [np.vstack([top, sample_poly([top[-1], (0.20, 0.92), (0.82, 0.92)], 12)[1:]])]
    elif sym == "3":
        return [np.vstack([arc(0.46, 0.27, 0.30, 0.22, -145, 95, 10),
                           arc(0.46, 0.72, 0.32, 0.24, -95, 155, 11)])]
    elif sym == "4":
        return [sample_poly([(0.58, 0.06), (0.16, 0.62), (0.86, 0.62)], 14),
                sample_poly([(0.62, 0.12), (0.62, 0.95)], 10)]
    elif sym == "5":
        body = np.vstack([sample_poly([(0.26, 0.12), (0.22, 0.48)], 6),
                          arc(0.48, 0.70, 0.30, 0.25, -130, 155, 12)])
        return [body, sample_poly([(0.26, 0.10), (0.80, 0.10)], 7)]
    elif sym == "6":
        return [np.vstack([arc(0.55, 0.48, 0.35, 0.44, -65, -200, 10),
                           arc(0.50, 0.70, 0.28, 0.24, 175, -185, 14)[1:]])]
    elif sym == "7":
        return [sample_poly([(0.18, 0.10), (0.82, 0.10), (0.42, 0.95)], 14)]
    elif sym == "8":
        return [arc(0.5, 0.28, 0.24, 0.21, -90, 270, 12),
                arc(0.5, 0.72, 0.28, 0.23, -90, 270, 12)]
    elif sym == "9":
        return [np.vstack([arc(0.48, 0.30, 0.27, 0.23, -20, -370, 14),
                           sample_poly([(0.72, 0.30), (0.55, 0.94)], 9)[1:]])]
    elif sym == "+":
        return [sample_poly([(0.12, 0.50), (0.88, 0.50)], 8),
                sample_poly([(0.50, 0.12), (0.50, 0.88)], 8)]
    elif sym == "-":
        return [sample_poly([(0.12, 0.50), (0.88, 0.50)], 8)]
    elif sym == "*":
        if v < 0.85:
            return [sample_poly([(0.16, 0.18), (0.84, 0.82)], 9),
                    sample_poly([(0.84, 0.18), (0.16, 0.82)], 9)]
        return [sample_poly([(0.16, 0.20), (0.84, 0.80)], 8),
                sample_poly([(0.84, 0.20), (0.16, 0.80)], 8),
                sample_poly([(0.50, 0.12), (0.50, 0.88)], 8)]
    elif sym == "/":
        if v < 0.70:
            return [sample_poly([(0.12, 0.50), (0.88, 0.50)], 8),
                    sample_poly([(0.48, 0.20), (0.52, 0.24)], 4),
                    sample_poly([(0.48, 0.78), (0.52, 0.82)], 4)]
        return [sample_poly([(0.88, 0.08), (0.12, 0.92)], 10)]
    elif sym == "(":
        return [arc(0.75, 0.50, 0.42, 0.48, 125, 235, 12)]
    elif sym == ")":
        return [arc(0.25, 0.50, 0.42, 0.48, -55, 55, 12)]
    elif sym == ".":
        return [arc(0.50, 0.88, 0.05, 0.05, 0, 300, 5)]
    elif sym == "=":
        return [sample_poly([(0.12, 0.36), (0.88, 0.36)], 8),
                sample_poly([(0.12, 0.64), (0.88, 0.64)], 8)]
    raise ValueError(sym)


def augment_strokes(strokes, sym, rng):
    line_y0 = rng.uniform(4.0, 14.0)
    line_h = rng.uniform(34.0, 50.0)
    if sym == ".":
        scale_h = line_h
    elif sym in ("-", "="):
        scale_h = line_h * rng.uniform(0.65, 0.95)
    elif sym in ("+", "*", "/"):
        scale_h = line_h * rng.uniform(0.68, 1.00)
    else:
        scale_h = line_h * rng.uniform(0.82, 1.08)

    scale_w = scale_h * rng.uniform(0.45, 1.25)
    if sym in ("-", "="):
        scale_w = scale_h * rng.uniform(0.55, 1.55)

    angle = np.deg2rad(rng.uniform(-11.0, 11.0))
    slant = rng.uniform(-0.18, 0.18)
    ca, sa = math.cos(angle), math.sin(angle)
    ox = rng.uniform(10.0, 180.0)
    oy = line_y0 + (line_h - scale_h) * rng.uniform(0.3, 0.7)

    out = []
    for si in rng.permutation(len(strokes)):
        pts = strokes[si].copy()
        t = np.linspace(0, 1, len(pts))
        pts[:, 0] += rng.uniform(-0.04, 0.04) * np.sin(np.pi * t + rng.uniform(0, 3)) + rng.normal(0, 0.014, len(pts))
        pts[:, 1] += rng.uniform(-0.04, 0.04) * np.sin(np.pi * t + rng.uniform(0, 3)) + rng.normal(0, 0.014, len(pts))
        cx, cy = pts[:, 0] - 0.5, pts[:, 1] - 0.5
        rx = cx * ca - cy * sa + slant * cy
        ry = cx * sa + cy * ca
        px = np.clip(np.round(ox + (rx + 0.5) * scale_w), 0, 255).astype(np.int32)
        py = np.clip(np.round(oy + (ry + 0.5) * scale_h), 0, 63).astype(np.int32)
        out.append(np.stack([px, py], axis=1))
    return out, int(round(line_y0)), int(round(line_h))


def strokes_to_bmp2b(strokes):
    """Exact PIC18 C 2-bit anti-aliased rasterizer (0..3): core=3, right/down=2, left/up=1."""
    bx0, by0, bx1, by1 = 255, 63, 0, 0
    for st in strokes:
        for x, y in st:
            if x < bx0: bx0 = int(x)
            if x > bx1: bx1 = int(x)
            if y < by0: by0 = int(y)
            if y > by1: by1 = int(y)
    bw, bh = bx1 - bx0, by1 - by0
    span = max(bw, bh, 4)
    off_x = (13 - (bw * 13) // span) // 2 + 1
    off_y = (13 - (bh * 13) // span) // 2 + 1
    bmp = np.zeros((16, 16), dtype=np.uint8)

    def stamp(u, v):
        bmp[v, u] = 3
        if u + 1 < 16 and bmp[v, u + 1] < 2: bmp[v, u + 1] = 2
        if v + 1 < 16 and bmp[v + 1, u] < 2: bmp[v + 1, u] = 2
        if u > 0 and bmp[v, u - 1] < 1: bmp[v, u - 1] = 1
        if v > 0 and bmp[v - 1, u] < 1: bmp[v - 1, u] = 1

    for st in strokes:
        if len(st) == 0: continue
        if len(st) == 1:
            u = max(0, min(15, off_x + ((int(st[0][0]) - bx0) * 13) // span))
            v = max(0, min(15, off_y + ((int(st[0][1]) - by0) * 13) // span))
            stamp(u, v)
            continue
        for k in range(len(st) - 1):
            u0 = max(0, min(15, off_x + ((int(st[k][0]) - bx0) * 13) // span))
            v0 = max(0, min(15, off_y + ((int(st[k][1]) - by0) * 13) // span))
            u1 = max(0, min(15, off_x + ((int(st[k + 1][0]) - bx0) * 13) // span))
            v1 = max(0, min(15, off_y + ((int(st[k + 1][1]) - by0) * 13) // span))
            dx, dy = u1 - u0, v1 - v0
            steps = max(abs(dx), abs(dy), 1)
            for s in range(steps + 1):
                u = u0 + (dx * s) // steps
                v = v0 + (dy * s) // steps
                stamp(u, v)
    return bmp, bw, bh, span, by0, by1


def make_topo(n_st, bw, bh, span, line_y0, line_h, by0, by1):
    t = np.empty(4, dtype=np.uint8)
    t[0] = min(127, n_st * 32)
    t[1] = min(127, (bw * 64) // max(1, bh))
    t[2] = min(127, (span * 127) // max(1, line_h))
    cy = (by0 + by1) // 2
    t[3] = max(0, min(127, ((cy - line_y0) * 127) // max(1, line_h)))
    return t


def mnist_to_bmp2b_topo(img28, label, rng, is_test=False):
    ys, xs = np.where(img28 > 45)
    if len(xs) == 0:
        return np.zeros((16, 16), dtype=np.uint8), np.zeros(4, dtype=np.uint8)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    span = max(bw, bh, 4)
    w16 = max(1, (bw * 13) // span)
    h16 = max(1, (bh * 13) // span)
    ox = (13 - w16) // 2 + 1
    oy = (13 - h16) // 2 + 1
    sub = cv2.resize(img28[y0:y1 + 1, x0:x1 + 1], (w16, h16), interpolation=cv2.INTER_AREA)
    bmp = np.zeros((16, 16), dtype=np.uint8)
    bmp[oy:oy + h16, ox:ox + w16] = np.clip(np.round(sub.astype(np.float32) / 85.0), 0, 3).astype(np.uint8)
    if is_test:
        n_st = 1
        line_h = int(round(span / 0.92))
        line_y0, by0, by1 = 0, 0, span
    else:
        n_st = 2 if (label in (4, 5, 7, 8) and rng.random() < 0.45) else 1
        line_h = max(span, int(round(span / rng.uniform(0.78, 1.05))))
        line_y0 = 0
        by0 = int(rng.integers(0, max(1, line_h - span + 1)))
        by1 = by0 + span
    return bmp, make_topo(n_st, bw, bh, span, line_y0, line_h, by0, by1)


def im2col(x, k, pad):
    B, H, W, C = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x
    Ho, Wo = H + 2 * pad - k + 1, W + 2 * pad - k + 1
    cols = np.empty((B, Ho, Wo, k, k, C), dtype=np.float32)
    for dy in range(k):
        for dx in range(k):
            cols[:, :, :, dy, dx, :] = xp[:, dy:dy + Ho, dx:dx + Wo, :]
    return cols.reshape(B, Ho, Wo, k * k * C)


def col2im(dcols, x_shape, k, pad):
    B, H, W, C = x_shape
    Ho, Wo = H + 2 * pad - k + 1, W + 2 * pad - k + 1
    dc = dcols.reshape(B, Ho, Wo, k, k, C)
    dxp = np.zeros((B, H + 2 * pad, W + 2 * pad, C), dtype=np.float32)
    for dy in range(k):
        for dx in range(k):
            dxp[:, dy:dy + Ho, dx:dx + Wo, :] += dc[:, :, :, dy, dx, :]
    return dxp[:, pad:pad + H, pad:pad + W, :] if pad > 0 else dxp


def maxpool2_fwd(a):
    B, H, W, C = a.shape
    ho, wo = H // 2, W // 2
    a4 = a[:, :ho * 2, :wo * 2, :].reshape(B, ho, 2, wo, 2, C).transpose(0, 1, 3, 5, 2, 4).reshape(B, ho, wo, C, 4)
    idx = np.argmax(a4, axis=-1)
    return np.take_along_axis(a4, idx[..., None], axis=-1)[..., 0], (a.shape, idx)


def maxpool2_bwd(dout, cache):
    (B, H, W, C), idx = cache
    ho, wo = H // 2, W // 2
    da4 = np.zeros((B, ho, wo, C, 4), dtype=np.float32)
    np.put_along_axis(da4, idx[..., None], dout[..., None], axis=-1)
    da = np.zeros((B, H, W, C), dtype=np.float32)
    da[:, :ho * 2, :wo * 2, :] = da4.reshape(B, ho, wo, C, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(B, ho * 2, wo * 2, C)
    return da


def random_shift_batch(xb, rng):
    B, H, W, _ = xb.shape
    out = np.zeros_like(xb)
    dxs = rng.integers(-1, 2, size=B)
    dys = rng.integers(-1, 2, size=B)
    for i in range(B):
        dx, dy = int(dxs[i]), int(dys[i])
        sx0, sx1 = max(0, -dx), min(W, W - dx)
        sy0, sy1 = max(0, -dy), min(H, H - dy)
        tx0, tx1 = max(0, dx), min(W, W + dx)
        ty0, ty1 = max(0, dy), min(H, H + dy)
        out[i, ty0:ty1, tx0:tx1, :] = xb[i, sy0:sy1, sx0:sx1, :]
    return out


def infer_exact_pic18_int8(bmps_u8, topos_u8, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b):
    """Exact bit-for-bit replica of PIC18 calc_main.c integer inference!"""
    N = len(bmps_u8)
    x = bmps_u8.astype(np.int32)[..., None]  # (N, 16, 16, 1) values 0..3
    # Conv1: 3x3 valid -> 14x14x8, >> 4, clip 0..127 -> 2x2 MaxPool -> 7x7x8
    cols1 = im2col(x.astype(np.float32), 3, 0).astype(np.int32)
    z1 = cols1 @ c1_w.astype(np.int32) + c1_b.astype(np.int32)
    a1 = np.clip(z1 >> 4, 0, 127)
    p1 = a1.reshape(N, 7, 2, 7, 2, 8).max(axis=(2, 4))  # (N, 7, 7, 8)
    # Conv2: 3x3 pad=1 -> 7x7x24, crop 6x6 -> 2x2 MaxPool -> 3x3x24 = 216
    cols2 = im2col(p1.astype(np.float32), 3, 1).astype(np.int32)[:, :6, :6, :]
    z2 = cols2 @ c2_w.astype(np.int32) + c2_b.astype(np.int32)
    a2 = np.clip(z2 >> 8, 0, 127)
    p2 = a2.reshape(N, 3, 2, 3, 2, 24).max(axis=(2, 4)).reshape(N, 216)
    feats = np.concatenate([p2, topos_u8.astype(np.int32)], axis=1)  # (N, 220)
    return feats @ fc_w.astype(np.int32) + fc_b.astype(np.int32)


def export_header(path, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b):
    lines = [
        "#ifndef CALC_MODEL_H",
        "#define CALC_MODEL_H",
        "#include <stdint.h>",
        "#define CALC_C1_OUT  8",
        "#define CALC_C2_OUT  24",
        "#define CALC_FC_IN   220",
        f"#define CALC_OUT_DIM {NUM_CLASSES}",
        'const char CALC_SYMS[CALC_OUT_DIM] = "' + "".join(SYMBOLS) + '";',
        f"const int16_t C1_B[CALC_C1_OUT] = {{{','.join(str(int(x)) for x in c1_b)}}};",
        f"const int16_t C2_B[CALC_C2_OUT] = {{{','.join(str(int(x)) for x in c2_b)}}};",
        f"const int16_t FC_B[CALC_OUT_DIM] = {{{','.join(str(int(x)) for x in fc_b)}}};",
        "const int8_t C1_W[9][CALC_C1_OUT] = {",
    ]
    for row in c1_w:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("const int8_t C2_W_T[CALC_C2_OUT][72] = {")
    for row in c2_w.T:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("const int8_t FC_W[CALC_FC_IN][CALC_OUT_DIM] = {")
    for row in fc_w:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("#endif")
    path.write_text("\n".join(lines) + "\n")
    sz = c1_w.size + c2_w.size + fc_w.size + (c1_b.size + c2_b.size + fc_b.size) * 2 + len(SYMBOLS)
    print(f"Exported {path} ({sz} B Flash)")


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    d = np.load(MNIST_PATH)
    xm_tr, ym_tr = d["x_train"], d["y_train"]
    xm_te, ym_te = d["x_test"], d["y_test"]

    print("Preparing 60,000 real MNIST + operators (16x16 2-bit grayscale)...")
    B_tr, T_tr, Y_tr = [], [], []
    for i in range(len(xm_tr)):
        b, t = mnist_to_bmp2b_topo(xm_tr[i], int(ym_tr[i]), rng, is_test=False)
        B_tr.append(b); T_tr.append(t); Y_tr.append(int(ym_tr[i]))

    B_m_te, T_m_te = [], []
    for i in range(len(xm_te)):
        b, t = mnist_to_bmp2b_topo(xm_te[i], int(ym_te[i]), rng, is_test=True)
        B_m_te.append(b); T_m_te.append(t)
    B_m_te = np.asarray(B_m_te, dtype=np.uint8)
    T_m_te = np.asarray(T_m_te, dtype=np.uint8)

    B_s_te, T_s_te, Y_s_te = [], [], []
    for ci, sym in enumerate(SYMBOLS):
        n_gen = 800 if ci < 10 else 4500
        for i in range(n_gen):
            st = generate_symbol_strokes(sym, rng)
            aug, ly0, lh = augment_strokes(st, sym, rng)
            bmp, bw, bh, span, by0, by1 = strokes_to_bmp2b(aug)
            topo = make_topo(len(aug), bw, bh, span, ly0, lh, by0, by1)
            if ci >= 10 and i >= n_gen - 300:
                B_s_te.append(bmp); T_s_te.append(topo); Y_s_te.append(ci)
            else:
                B_tr.append(bmp); T_tr.append(topo); Y_tr.append(ci)

    B_tr = np.asarray(B_tr, dtype=np.uint8)
    T_tr = np.asarray(T_tr, dtype=np.uint8)
    Y_tr = np.asarray(Y_tr, dtype=np.int32)
    B_s_te = np.asarray(B_s_te, dtype=np.uint8)
    T_s_te = np.asarray(T_s_te, dtype=np.uint8)
    Y_s_te = np.asarray(Y_s_te, dtype=np.int32)
    print(f"Dataset ready: {len(Y_tr)} train samples ({time.time()-t0:.1f}s)")

    # Train 2-Layer LeNet-Tiny CNN (C3(8) -> Pool2 -> C3(24) -> Pool2 -> [216 + 4 topo] -> 18)
    W1 = rng.normal(0, math.sqrt(2.0 / 9.0), (9, 8)).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / 72.0), (72, 24)).astype(np.float32)
    b2 = np.zeros(24, dtype=np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / 220.0), (220, NUM_CLASSES)).astype(np.float32)
    bf = np.zeros(NUM_CLASSES, dtype=np.float32)
    params = [W1, b1, W2, b2, Wf, bf]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    step = 0

    X_f = (B_tr.astype(np.float32) / 3.0)[..., None]
    T_f = T_tr.astype(np.float32) / 127.0

    for ep in range(20):
        lr = 0.005 if ep < 13 else 0.0015
        perm = rng.permutation(len(Y_tr))
        for i in range(0, len(Y_tr), 256):
            idx = perm[i:i + 256]
            xb = random_shift_batch(X_f[idx], rng)
            tb, yb = T_f[idx], Y_tr[idx]
            B = len(yb)

            c1 = im2col(xb, 3, 0)
            z1 = c1 @ W1 + b1
            a1 = np.maximum(0.0, z1)
            p1, pc1 = maxpool2_fwd(a1)

            c2 = im2col(p1, 3, 1)
            z2 = c2 @ W2 + b2
            a2 = np.maximum(0.0, z2)
            p2, pc2 = maxpool2_fwd(a2)

            feat = np.concatenate([p2.reshape(B, 216), tb], axis=1)
            lg = feat @ Wf + bf
            lg -= lg.max(axis=1, keepdims=True)
            ex = np.exp(lg)
            pr = ex / ex.sum(axis=1, keepdims=True)
            dl = pr
            dl[np.arange(B), yb] -= 1.0
            dl /= B

            dWf = feat.T @ dl + 1.5e-4 * Wf
            dbf = dl.sum(axis=0)
            dp2 = (dl @ Wf[:216].T).reshape(p2.shape)

            da2 = maxpool2_bwd(dp2, pc2)
            dz2 = da2 * (z2 > 0)
            dW2 = c2.reshape(-1, 72).T @ dz2.reshape(-1, 24)
            db2 = dz2.sum(axis=(0, 1, 2))
            dp1 = col2im(dz2 @ W2.T, p1.shape, 3, 1)

            da1 = maxpool2_bwd(dp1, pc1)
            dz1 = da1 * (z1 > 0)
            dW1 = c1.reshape(-1, 9).T @ dz1.reshape(-1, 8)
            db1 = dz1.sum(axis=(0, 1, 2))

            step += 1
            for p, g, m, v in zip(params, [dW1, db1, dW2, db2, dWf, dbf], ms, vs):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * (g * g)
                p -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)

    # Exact PIC18 INT8 Quantization (zero scale mismatch!)
    s1 = float(np.max(np.abs(W1))) / 127.0 + 1e-8
    c1_w = np.clip(np.round(W1 / s1), -127, 127).astype(np.int8)
    c1_b = np.clip(np.round(b1 * 3.0 / s1), -32000, 32000).astype(np.int16)
    scale_p1 = s1 * 16.0 / 3.0  # a1_int = (z1_int >> 4) -> represents a1_int * scale_p1

    s2 = float(np.max(np.abs(W2))) / 127.0 + 1e-8
    c2_w = np.clip(np.round(W2 / s2), -127, 127).astype(np.int8)
    c2_b = np.clip(np.round(b2 / (scale_p1 * s2)), -32000, 32000).astype(np.int16)
    scale_p2 = scale_p1 * s2 * 256.0  # a2_int = (z2_int >> 8) -> represents a2_int * scale_p2

    # Combine FC weights for p2 (scale_p2) and topo (1/127) into one shared INT8 scale
    Wf_eff = np.empty_like(Wf)
    Wf_eff[:216] = Wf[:216] * scale_p2
    Wf_eff[216:] = Wf[216:] / 127.0
    sf = float(np.max(np.abs(Wf_eff))) / 127.0 + 1e-8
    fc_w = np.clip(np.round(Wf_eff / sf), -127, 127).astype(np.int8)
    fc_b = np.clip(np.round(bf / sf), -32000, 32000).astype(np.int16)

    out_m = infer_exact_pic18_int8(B_m_te, T_m_te, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)
    acc_m10 = np.mean(np.argmax(out_m[:, :10], axis=1) == ym_te) * 100.0
    acc_m18 = np.mean(np.argmax(out_m, axis=1) == ym_te) * 100.0
    out_s = infer_exact_pic18_int8(B_s_te, T_s_te, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)
    acc_s = np.mean(np.argmax(out_s, axis=1) == Y_s_te) * 100.0
    print(f"2L LeNet-Tiny REAL MNIST 10,000-Test INT8: 10-digit = {acc_m10:.2f}% | 18-class = {acc_m18:.2f}%")
    print(f"Math Operators (+-*/().=) INT8 Acc = {acc_s:.2f}% (total {time.time()-t0:.1f}s)")
    export_header(PIC / "calc_model.h", c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)


if __name__ == "__main__":
    main()
