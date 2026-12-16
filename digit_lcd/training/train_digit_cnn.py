"""
Train & export pure 10-class (0-9) 16x16 2-Layer LeNet-Tiny INT8 CNN (digit_model.h)
for the physical touch LCD firmware (no math operator symbols, pure 216->10 head).
"""
import json
import math
import os
import time
from pathlib import Path
import numpy as np

from train_calc_model import (
    augment_strokes,
    col2im,
    generate_symbol_strokes,
    im2col,
    maxpool2_bwd,
    maxpool2_fwd,
    mnist_to_bmp2b_topo,
    random_shift_batch,
    strokes_to_bmp2b,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PIC = ROOT_DIR / "firmware"
REAL_PIC_PATH = ROOT_DIR / "dataset" / "handwritten_data.jsonl"


def resolve_mnist_path() -> Path:
    env_p = os.environ.get("MNIST_PATH")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (
        ROOT_DIR / "dataset" / "mnist.npz",
        ROOT_DIR.parent.parent / "dataset" / "mnist.npz",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("mnist.npz not found; set MNIST_PATH=/path/to/mnist.npz")


def load_real_pic_16x16_2bit():
    rows = [json.loads(l) for l in REAL_PIC_PATH.read_text().splitlines() if l.strip()]
    bmps, labels = [], []
    for r in rows:
        b = np.frombuffer(bytes.fromhex(r["bitmap_hex"]), dtype=np.uint8).reshape(64, 8)
        m = np.rot90(np.unpackbits(b, bitorder="little", axis=1), 2)
        ys, xs = np.where(m > 0)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        span = max(x1 - x0 + 1, y1 - y0 + 1)
        margin = (span * 4 + 31) // 32
        side = span + 2 * margin
        left16 = 8 * (x0 + x1 + 1) - 8 * side
        top16 = 8 * (y0 + y1 + 1) - 8 * side
        area = side * side
        out = np.zeros((16, 16), dtype=np.uint8)
        for gy in range(16):
            y0_16 = top16 + gy * side
            y1_16 = y0_16 + side
            sy0 = max(0, y0_16 >> 4)
            sy1 = min(63, (y1_16 - 1) >> 4)
            for gx in range(16):
                x0_16 = left16 + gx * side
                x1_16 = x0_16 + side
                sx0 = max(0, x0_16 >> 4)
                sx1 = min(63, (x1_16 - 1) >> 4)
                if sy0 > sy1 or sx0 > sx1:
                    continue
                acc = 0
                for sy in range(sy0, sy1 + 1):
                    oy = min((sy + 1) << 4, y1_16) - max(sy << 4, y0_16)
                    for sx in range(sx0, sx1 + 1):
                        if m[sy, sx]:
                            ox = min((sx + 1) << 4, x1_16) - max(sx << 4, x0_16)
                            acc += ox * oy
                out[gy, gx] = min(3, int((acc * 6 + area // 2) // area))
        bmps.append(out)
        labels.append(int(r["label"]))
    return np.asarray(bmps, dtype=np.uint8), np.asarray(labels, dtype=np.int32)


def infer_digit_int8(bmps_u8, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b):
    N = len(bmps_u8)
    x = bmps_u8.astype(np.int32)[..., None]
    cols1 = im2col(x.astype(np.float32), 3, 0).astype(np.int32)
    z1 = cols1 @ c1_w.astype(np.int32) + c1_b.astype(np.int32)
    p1 = np.clip(z1 >> 4, 0, 127).reshape(N, 7, 2, 7, 2, 8).max(axis=(2, 4))
    cols2 = im2col(p1.astype(np.float32), 3, 1).astype(np.int32)[:, :6, :6, :]
    z2 = cols2 @ c2_w.astype(np.int32) + c2_b.astype(np.int32)
    p2 = np.clip(z2 >> 8, 0, 127).reshape(N, 3, 2, 3, 2, 24).max(axis=(2, 4)).reshape(N, 216)
    return p2 @ fc_w.astype(np.int32) + fc_b.astype(np.int32)


def export_digit_header(path: Path, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b):
    lines = [
        "#ifndef DIGIT_MODEL_H",
        "#define DIGIT_MODEL_H",
        "#include <stdint.h>",
        "#define DIGIT_C1_OUT  8",
        "#define DIGIT_C2_OUT  24",
        "#define DIGIT_FC_IN   216",
        "#define DIGIT_OUT_DIM 10",
        f"const int16_t D_C1_B[DIGIT_C1_OUT] = {{{','.join(str(int(x)) for x in c1_b)}}};",
        f"const int16_t D_C2_B[DIGIT_C2_OUT] = {{{','.join(str(int(x)) for x in c2_b)}}};",
        f"const int16_t D_FC_B[DIGIT_OUT_DIM] = {{{','.join(str(int(x)) for x in fc_b)}}};",
        "const int8_t D_C1_W[9][DIGIT_C1_OUT] = {",
    ]
    for row in c1_w:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("const int8_t D_C2_W_T[DIGIT_C2_OUT][72] = {")
    for row in c2_w.T:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("const int8_t D_FC_W[DIGIT_FC_IN][DIGIT_OUT_DIM] = {")
    for row in fc_w:
        lines.append("    {" + ",".join(str(int(x)) for x in row) + "},")
    lines.append("};")
    lines.append("#endif")
    path.write_text("\n".join(lines) + "\n")
    sz = c1_w.size + c2_w.size + fc_w.size + (c1_b.size + c2_b.size + fc_b.size) * 2
    print(f"Exported {path} ({sz} B Flash)")


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    d = np.load(resolve_mnist_path())
    xm_tr, ym_tr = d["x_train"], d["y_train"]
    xm_te, ym_te = d["x_test"], d["y_test"]

    print("Preparing 60,000 real MNIST + 12,000 thin-stroke digits (pure 10-class 0-9)...")
    B_tr, Y_tr = [], []
    for i in range(len(xm_tr)):
        b, _ = mnist_to_bmp2b_topo(xm_tr[i], int(ym_tr[i]), rng, is_test=False)
        B_tr.append(b)
        Y_tr.append(int(ym_tr[i]))

    for dig in range(10):
        sym = str(dig)
        for _ in range(1200):
            st = generate_symbol_strokes(sym, rng)
            aug, _, _ = augment_strokes(st, sym, rng)
            bmp, _, _, _, _, _ = strokes_to_bmp2b(aug)
            B_tr.append(bmp)
            Y_tr.append(dig)

    B_m_te = np.asarray([mnist_to_bmp2b_topo(xm_te[i], int(ym_te[i]), rng, is_test=True)[0] for i in range(len(xm_te))], dtype=np.uint8)
    B_tr = np.asarray(B_tr, dtype=np.uint8)
    Y_tr = np.asarray(Y_tr, dtype=np.int32)
    B_real, Y_real = load_real_pic_16x16_2bit()
    print(f"Dataset ready: {len(Y_tr)} train samples ({time.time()-t0:.1f}s)")

    W1 = rng.normal(0, math.sqrt(2.0 / 9.0), (9, 8)).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / 72.0), (72, 24)).astype(np.float32)
    b2 = np.zeros(24, dtype=np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / 216.0), (216, 10)).astype(np.float32)
    bf = np.zeros(10, dtype=np.float32)
    params = [W1, b1, W2, b2, Wf, bf]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    step = 0
    X_f = (B_tr.astype(np.float32) / 3.0)[..., None]

    epochs = 24
    for ep in range(epochs):
        lr = 0.005 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        perm = rng.permutation(len(Y_tr))
        for i in range(0, len(Y_tr), 256):
            idx = perm[i:i + 256]
            xb = random_shift_batch(X_f[idx], rng)
            yb = Y_tr[idx]
            B = len(yb)

            c1 = im2col(xb, 3, 0)
            z1 = c1 @ W1 + b1
            p1, pc1 = maxpool2_fwd(np.maximum(0.0, z1))

            c2 = im2col(p1, 3, 1)
            z2 = c2 @ W2 + b2
            p2, pc2 = maxpool2_fwd(np.maximum(0.0, z2))

            feat = p2.reshape(B, 216)
            lg = feat @ Wf + bf
            lg -= lg.max(axis=1, keepdims=True)
            ex = np.exp(lg)
            dl = ex / ex.sum(axis=1, keepdims=True)
            dl[np.arange(B), yb] -= 1.0
            dl /= B

            dWf = feat.T @ dl + 1.5e-4 * Wf
            dbf = dl.sum(axis=0)
            dp2 = (dl @ Wf.T).reshape(p2.shape)

            dz2 = maxpool2_bwd(dp2, pc2) * (z2 > 0)
            dW2 = c2.reshape(-1, 72).T @ dz2.reshape(-1, 24)
            db2 = dz2.sum(axis=(0, 1, 2))
            dp1 = col2im(dz2 @ W2.T, p1.shape, 3, 1)

            dz1 = maxpool2_bwd(dp1, pc1) * (z1 > 0)
            dW1 = c1.reshape(-1, 9).T @ dz1.reshape(-1, 8)
            db1 = dz1.sum(axis=(0, 1, 2))

            step += 1
            for p, g, m, v in zip(params, [dW1, db1, dW2, db2, dWf, dbf], ms, vs):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * (g * g)
                p -= lr * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)

    s1 = float(np.max(np.abs(W1))) / 127.0 + 1e-8
    c1_w = np.clip(np.round(W1 / s1), -127, 127).astype(np.int8)
    c1_b = np.clip(np.round(b1 * 3.0 / s1), -32000, 32000).astype(np.int16)
    scale_p1 = s1 * 16.0 / 3.0

    s2 = float(np.max(np.abs(W2))) / 127.0 + 1e-8
    c2_w = np.clip(np.round(W2 / s2), -127, 127).astype(np.int8)
    c2_b = np.clip(np.round(b2 / (scale_p1 * s2)), -32000, 32000).astype(np.int16)
    scale_p2 = scale_p1 * s2 * 256.0

    Wf_eff = Wf * scale_p2
    sf = float(np.max(np.abs(Wf_eff))) / 127.0 + 1e-8
    fc_w = np.clip(np.round(Wf_eff / sf), -127, 127).astype(np.int8)
    fc_b = np.clip(np.round(bf / sf), -32000, 32000).astype(np.int16)

    out_m = infer_digit_int8(B_m_te, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)
    acc_m = np.mean(np.argmax(out_m, axis=1) == ym_te) * 100.0
    out_r = infer_digit_int8(B_real, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)
    acc_r = np.mean(np.argmax(out_r, axis=1) == Y_real) * 100.0
    print(f"Pure 10-Class 2L CNN INT8 -> MNIST 10k: {acc_m:.2f}% | Real PIC N=50: {acc_r:.1f}% ({time.time()-t0:.1f}s)")
    export_digit_header(PIC / "digit_model.h", c1_w, c1_b, c2_w, c2_b, fc_w, fc_b)


if __name__ == "__main__":
    main()
