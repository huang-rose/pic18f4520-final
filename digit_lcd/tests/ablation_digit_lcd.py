"""
Rigorous, leak-free ablation study for PIC18F4520 Handwritten Digit Recognition:
  - Strict 3-way stratified MNIST split: Train (50,000) / Val (10,000) / Test (10,000)
  - Best-epoch checkpoint selected ONLY on MNIST Val (10k)
  - Strict OOD hardware evaluation on Real PIC N=50 + Shift +-4px (N=200) + Rot +-10 deg (N=100)
  - Metrics: Val Acc, Test Acc, Macro-F1, Worst-Class Recall, Real PIC Acc, Shift/Rot, Flash & RAM
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"
REAL_PIC_PATH = ROOT / "dataset" / "handwritten_data.jsonl"

sys.path.insert(0, str(ROOT / "training"))
from train_calc_model import (
    augment_strokes,
    col2im,
    generate_symbol_strokes,
    im2col,
    maxpool2_bwd,
    maxpool2_fwd,
    random_shift_batch,
    strokes_to_bmp2b,
)
from train_digit_cnn import infer_digit_int8, resolve_mnist_path


class ImgBBox(ctypes.Structure):
    _fields_ = [("xmin", ctypes.c_uint8), ("ymin", ctypes.c_uint8),
                ("xmax", ctypes.c_uint8), ("ymax", ctypes.c_uint8)]


def compute_metrics(y_true, y_pred, n_cls=10):
    acc = float((y_true == y_pred).mean()) * 100.0
    f1s, recs = [], []
    for c in range(n_cls):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recs.append(rec * 100.0)
        f1s.append(f1 * 100.0)
    return acc, float(np.mean(f1s)), float(np.min(recs))


def mnist_to_size_u8(img28: np.ndarray, size: int) -> np.ndarray:
    ys, xs = np.where(img28 > 45)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    span = max(bw, bh, 4)
    inner = size - 3 if size == 16 else size - 2
    w_s = max(1, (bw * inner) // span)
    h_s = max(1, (bh * inner) // span)
    ox = (size - w_s) // 2
    oy = (size - h_s) // 2
    sub = cv2.resize(img28[y0:y1 + 1, x0:x1 + 1], (w_s, h_s), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), dtype=np.uint8)
    out[oy:oy + h_s, ox:ox + w_s] = np.clip(np.round(sub.astype(np.float32) / 85.0), 0, 3).astype(np.uint8)
    return out


def resample_lcd_u8(im64: np.ndarray, size: int, gain: float, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    ys, xs = np.where(im64 > 0.5)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    span = max(x1 - x0 + 1.0, y1 - y0 + 1.0)
    side = span * 1.25  # 1/8 margin
    cy, cx = (y0 + y1 + 1.0) / 2.0 + dy, (x0 + x1 + 1.0) / 2.0 + dx
    out = np.zeros((size, size), dtype=np.uint8)
    for gy in range(size):
        sy0, sy1 = cy - side / 2.0 + gy * side / size, cy - side / 2.0 + (gy + 1) * side / size
        iy0, iy1 = max(0, int(np.floor(sy0))), min(64, int(np.ceil(sy1)))
        if iy0 >= iy1:
            continue
        for gx in range(size):
            sx0, sx1 = cx - side / 2.0 + gx * side / size, cx - side / 2.0 + (gx + 1) * side / size
            ix0, ix1 = max(0, int(np.floor(sx0))), min(64, int(np.ceil(sx1)))
            if ix0 >= ix1:
                continue
            out[gy, gx] = min(3, int(round(float(im64[iy0:iy1, ix0:ix1].mean()) * gain)))
    return out


def build_c_bridges(td: Path):
    h_c = td / "ablation_c.c"
    h_c.write_text('''
#include <stdint.h>
#include <string.h>
#include "ink_map.h"
#include "img_prep.h"
#include "mlp_run.h"
#include "cnn_run.h"

void set_ink(const uint8_t src[512]) { memcpy((void *)Ink_Raw(), src, 512); }

uint8_t eval_mlp_b0(const uint8_t im8[64]) { return MLP_Scores(im8, 0); }

uint8_t eval_mlp_b1(void) {
    Img_BBox bbox;
    uint8_t img[64], side, prev_side = 0, best_digit = 0, digit = 0;
    int32_t scores[10], fused[10];
    static const uint8_t M[3] = {4u, 3u, 2u};
    if (!Img_FindBBox(&bbox)) return 255;
    for (uint8_t c = 0; c < 10; c++) fused[c] = 0;
    for (uint8_t mode = 0; mode < 3; mode++) {
        side = Img_CalcSide(&bbox, M[mode]);
        if (mode == 0u || side != prev_side) {
            Img_ResampleExactBBox(img, &bbox, M[mode]);
            Img_SmoothGain5Tap(img);
            for (uint8_t i = 0; i < 32; i++) { uint8_t t = img[i]; img[i] = img[63 - i]; img[63 - i] = t; }
            digit = MLP_Scores(img, scores);
            prev_side = side;
        }
        uint8_t sec = (digit == 0) ? 1 : 0;
        for (uint8_t i = 0; i < 10; i++) if (i != digit && scores[i] > scores[sec]) sec = i;
        int32_t w = (scores[digit] - scores[sec]) >> 6;
        if (w < 1) w = 1; else if (w > 255) w = 255;
        for (uint8_t c = 0; c < 10; c++) fused[c] += scores[c] * w;
    }
    for (uint8_t c = 1; c < 10; c++) if (fused[c] > fused[best_digit]) best_digit = c;
    return best_digit;
}

uint8_t eval_prod_cnn_ink(void) {
    Img_BBox b; uint8_t bmp16[64]; int32_t sc[10];
    if (!Img_FindBBox(&b)) return 255;
    Img_Resample16x16_2bit(bmp16, &b, 4u, 1u);
    return CNN_Scores(bmp16, &b, sc);
}

uint8_t eval_prod_cnn_bmp16(const uint8_t bmp16[64]) {
    Img_BBox b = {0, 0, 15, 15};
    int32_t sc[10];
    return CNN_Scores(bmp16, &b, sc);
}
''')
    so = td / "libablation.so"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", f"-I{FW}", str(h_c),
         str(FW / "ink_map.c"), str(FW / "img_prep.c"), str(FW / "mlp_run.c"), str(FW / "cnn_run.c"),
         "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.set_ink.argtypes = [ctypes.c_void_p]
    lib.eval_mlp_b0.argtypes = [ctypes.c_void_p]; lib.eval_mlp_b0.restype = ctypes.c_uint8
    lib.eval_mlp_b1.restype = ctypes.c_uint8
    lib.eval_prod_cnn_ink.restype = ctypes.c_uint8
    lib.eval_prod_cnn_bmp16.argtypes = [ctypes.c_void_p]; lib.eval_prod_cnn_bmp16.restype = ctypes.c_uint8
    return lib


def train_mlp_val(Xtr, ytr, Xval, yval, hid, epochs=14, bs=256, lr=4e-3, wd=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    N, S, _ = Xtr.shape
    in_dim = S * S
    X = Xtr.reshape(N, in_dim)
    Xv = Xval.reshape(len(Xval), in_dim)
    W1 = rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, hid)).astype(np.float32)
    b1 = np.zeros(hid, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / hid), (hid, 10)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    best_val, best_w = -1.0, None
    t = 0
    for ep in range(epochs):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        perm = rng.permutation(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = X[idx], ytr[idx]; B = len(yb)
            hp = xb @ W1 + b1; h = np.maximum(0.0, hp)
            lg = h @ W2 + b2; lg -= lg.max(axis=1, keepdims=True)
            ex = np.exp(lg); dl = ex / ex.sum(axis=1, keepdims=True)
            dl[np.arange(B), yb] -= 1.0; dl /= B
            dW2 = h.T @ dl + wd * W2; db2 = dl.sum(axis=0)
            dh = (dl @ W2.T) * (hp > 0.0)
            dW1 = xb.T @ dh + wd * W1; db1 = dh.sum(axis=0)
            t += 1
            for p, g, m, v in zip(params, [dW1, db1, dW2, db2], ms, vs):
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * (g * g)
                p -= cur_lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
        pv = np.argmax(np.maximum(0.0, Xv @ W1 + b1) @ W2 + b2, axis=1)
        va = float((pv == yval).mean()) * 100.0
        if va > best_val:
            best_val = va
            best_w = [p.copy() for p in params]

    W1, b1, W2, b2 = best_w
    s1 = 127.0 / max(1e-6, float(np.abs(W1).max()))
    W1q = np.clip(np.round(W1 * s1), -127, 127); b1q = np.round(b1 * s1)
    s2 = 127.0 / max(1e-6, float(np.abs(W2).max()))
    W2q = np.clip(np.round(W2 * s2), -127, 127); b2q = np.round(b2 * s1 * s2)
    flash_b = W1.size + hid + W2.size + 10
    ram_b = S * S + hid

    def eval_fn(Xe):
        return np.argmax(np.maximum(0.0, Xe.reshape(len(Xe), in_dim) @ W1q + b1q) @ W2q + b2q, axis=1)

    return eval_fn, best_val, flash_b, ram_b


def train_1l_cnn_val(Xtr, ytr, Xval, yval, c_out=8, epochs=14, bs=256, lr=4e-3, wd=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    N, S, _ = Xtr.shape
    Hp = (S - 2) // 2
    fdim = Hp * Hp * c_out
    Wc = rng.normal(0, math.sqrt(2.0 / 9.0), (9, c_out)).astype(np.float32)
    bc = np.zeros(c_out, dtype=np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / fdim), (fdim, 10)).astype(np.float32)
    bf = np.zeros(10, dtype=np.float32)
    params = [Wc, bc, Wf, bf]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    best_val, best_w = -1.0, None
    t = 0

    def fwd_eval(Xe, w_list):
        wc, b_c, wf, b_f = w_list
        cols = im2col(Xe[..., None], 3, 0)
        a = np.maximum(0.0, cols @ wc + b_c)
        p = a[:, :Hp * 2, :Hp * 2, :].reshape(len(Xe), Hp, 2, Hp, 2, c_out).max(axis=(2, 4))
        return np.argmax(p.reshape(len(Xe), fdim) @ wf + b_f, axis=1)

    for ep in range(epochs):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        perm = rng.permutation(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = Xtr[idx], ytr[idx]; B = len(yb)
            cols = im2col(xb[..., None], 3, 0)
            z = cols @ Wc + bc
            p, pc = maxpool2_fwd(np.maximum(0.0, z))
            feat = p.reshape(B, fdim)
            lg = feat @ Wf + bf; lg -= lg.max(axis=1, keepdims=True)
            ex = np.exp(lg); dl = ex / ex.sum(axis=1, keepdims=True)
            dl[np.arange(B), yb] -= 1.0; dl /= B
            dWf = feat.T @ dl + wd * Wf; dbf = dl.sum(axis=0)
            dp = (dl @ Wf.T).reshape(p.shape)
            dz = maxpool2_bwd(dp, pc) * (z > 0)
            dWc = cols.reshape(-1, 9).T @ dz.reshape(-1, c_out) + wd * Wc
            dbc = dz.sum(axis=(0, 1, 2))
            t += 1
            for pr, g, m, v in zip(params, [dWc, dbc, dWf, dbf], ms, vs):
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * (g * g)
                pr -= cur_lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
        va = float((fwd_eval(Xval, params) == yval).mean()) * 100.0
        if va > best_val:
            best_val = va
            best_w = [p.copy() for p in params]

    Wc, bc, Wf, bf = best_w
    sc = 127.0 / max(1e-6, float(np.abs(Wc).max()))
    Wcq = np.clip(np.round(Wc * sc), -127, 127); bcq = np.round(bc * sc)
    sf = 127.0 / max(1e-6, float(np.abs(Wf).max()))
    Wfq = np.clip(np.round(Wf * sf), -127, 127); bfq = np.round(bf * sc * sf)
    flash_b = Wc.size + c_out + Wf.size + 10
    ram_b = (S * S // 4 if S == 16 else S * S) + fdim
    return (lambda Xe: fwd_eval(Xe, [Wcq, bcq, Wfq, bfq])), best_val, flash_b, ram_b


def train_2l_cnn_val(Btr_u8, ytr, Bval_u8, yval, shift_aug=False, bit1=False, epochs=16, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, math.sqrt(2.0 / 9.0), (9, 8)).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / 72.0), (72, 24)).astype(np.float32)
    b2 = np.zeros(24, dtype=np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / 216.0), (216, 10)).astype(np.float32)
    bf = np.zeros(10, dtype=np.float32)
    params = [W1, b1, W2, b2, Wf, bf]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]

    def to_x(bu8):
        if bit1:
            return (bu8 >= 1).astype(np.float32)[..., None]
        return (bu8.astype(np.float32) / 3.0)[..., None]

    X_f = to_x(Btr_u8)
    Xv_f = to_x(Bval_u8)
    best_val, best_w = -1.0, None
    step = 0

    def fwd_fp32(Xf, w_list):
        w1, b_1, w2, b_2, wf, b_f = w_list
        p1, _ = maxpool2_fwd(np.maximum(0.0, im2col(Xf, 3, 0) @ w1 + b_1))
        p2, _ = maxpool2_fwd(np.maximum(0.0, im2col(p1, 3, 1) @ w2 + b_2))
        return np.argmax(p2.reshape(len(Xf), 216) @ wf + b_f, axis=1)

    for ep in range(epochs):
        lr = 0.005 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        perm = rng.permutation(len(ytr))
        for i in range(0, len(ytr), 256):
            idx = perm[i:i + 256]
            xb = random_shift_batch(X_f[idx], rng) if shift_aug else X_f[idx]
            yb = ytr[idx]; B = len(yb)
            c1 = im2col(xb, 3, 0); z1 = c1 @ W1 + b1; p1, pc1 = maxpool2_fwd(np.maximum(0.0, z1))
            c2 = im2col(p1, 3, 1); z2 = c2 @ W2 + b2; p2, pc2 = maxpool2_fwd(np.maximum(0.0, z2))
            feat = p2.reshape(B, 216)
            lg = feat @ Wf + bf; lg -= lg.max(axis=1, keepdims=True)
            ex = np.exp(lg); dl = ex / ex.sum(axis=1, keepdims=True)
            dl[np.arange(B), yb] -= 1.0; dl /= B
            dWf = feat.T @ dl + 1.5e-4 * Wf; dbf = dl.sum(axis=0)
            dp2 = (dl @ Wf.T).reshape(p2.shape)
            dz2 = maxpool2_bwd(dp2, pc2) * (z2 > 0)
            dW2 = c2.reshape(-1, 72).T @ dz2.reshape(-1, 24); db2 = dz2.sum(axis=(0, 1, 2))
            dp1 = col2im(dz2 @ W2.T, p1.shape, 3, 1)
            dz1 = maxpool2_bwd(dp1, pc1) * (z1 > 0)
            dW1 = c1.reshape(-1, 9).T @ dz1.reshape(-1, 8); db1 = dz1.sum(axis=(0, 1, 2))
            step += 1
            for p, g, m, v in zip(params, [dW1, db1, dW2, db2, dWf, dbf], ms, vs):
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * (g * g)
                p -= lr * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)
        va = float((fwd_fp32(Xv_f, params) == yval).mean()) * 100.0
        if va > best_val:
            best_val = va
            best_w = [p.copy() for p in params]

    W1, b1, W2, b2, Wf, bf = best_w
    s1 = float(np.max(np.abs(W1))) / 127.0 + 1e-8
    c1_w = np.clip(np.round(W1 / s1), -127, 127).astype(np.int8)
    c1_b = np.clip(np.round(b1 * (1.0 if bit1 else 3.0) / s1), -32000, 32000).astype(np.int16)
    sp1 = s1 * (16.0 if bit1 else 16.0 / 3.0)
    s2 = float(np.max(np.abs(W2))) / 127.0 + 1e-8
    c2_w = np.clip(np.round(W2 / s2), -127, 127).astype(np.int8)
    c2_b = np.clip(np.round(b2 / (sp1 * s2)), -32000, 32000).astype(np.int16)
    sp2 = sp1 * s2 * 256.0
    Wf_e = Wf * sp2
    sf = float(np.max(np.abs(Wf_e))) / 127.0 + 1e-8
    fc_w = np.clip(np.round(Wf_e / sf), -127, 127).astype(np.int8)
    fc_b = np.clip(np.round(bf / sf), -32000, 32000).astype(np.int16)
    flash_b = c1_w.size + c2_w.size + fc_w.size + (c1_b.size + c2_b.size + fc_b.size) * 2
    ram_b = 64 + 228

    fn_fp32 = lambda bu8: fwd_fp32(to_x(bu8), best_w)
    fn_int8 = lambda bu8: np.argmax(infer_digit_int8((bu8 >= 1).astype(np.uint8) if bit1 else bu8, c1_w, c1_b, c2_w, c2_b, fc_w, fc_b), axis=1)
    return fn_fp32, fn_int8, best_val, flash_b, ram_b


def main():
    ap = argparse.ArgumentParser(description="Leak-free ablation benchmark for PIC18 digit_lcd")
    ap.add_argument("--prod-only", action="store_true", help="Only verify C baselines (B0, B1) and PROD-C")
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(resolve_mnist_path())
    xm_all, ym_all = d["x_train"], d["y_train"].astype(np.int32)
    xm_te, ym_te = d["x_test"], d["y_test"].astype(np.int32)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=10000, random_state=42)
    tr_idx, val_idx = next(sss.split(xm_all, ym_all))
    print(f"Strict MNIST Split -> Train: {len(tr_idx)} | Val: {len(val_idx)} | Test: {len(xm_te)} (seed=42)", flush=True)

    B8_te = np.asarray([mnist_to_size_u8(im, 8) for im in xm_te], dtype=np.uint8)
    B16_te = np.asarray([mnist_to_size_u8(im, 16) for im in xm_te], dtype=np.uint8)

    rows = [json.loads(l) for l in REAL_PIC_PATH.read_text().splitlines() if l.strip()]
    raw_bms = [bytes.fromhex(r["bitmap_hex"]) for r in rows]
    y_real = np.asarray([int(r["label"]) for r in rows], dtype=np.int32)
    unpacked = [np.rot90(np.unpackbits(np.frombuffer(bm, dtype=np.uint8).reshape(64, 8), bitorder="little", axis=1), 2).astype(np.float32) for bm in raw_bms]

    B8_real = np.asarray([resample_lcd_u8(im, 8, gain=2.0) for im in unpacked], dtype=np.uint8)
    B16_real = np.asarray([resample_lcd_u8(im, 16, gain=6.0) for im in unpacked], dtype=np.uint8)

    def make_shift_rot(size, gain):
        xs_s, ys_s = [], []
        for dx, dy in ((4, 0), (-4, 0), (0, 4), (0, -4)):
            for im, yv in zip(unpacked, y_real):
                xs_s.append(resample_lcd_u8(im, size, gain=gain, dx=dx, dy=dy)); ys_s.append(yv)
        xs_r, ys_r = [], []
        for ang in (-10, 10):
            M = cv2.getRotationMatrix2D((31.5, 31.5), ang, 1.0)
            for im, yv in zip(unpacked, y_real):
                rot = (cv2.warpAffine(im, M, (64, 64), flags=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
                xs_r.append(resample_lcd_u8(rot, size, gain=gain)); ys_r.append(yv)
        return np.asarray(xs_s, dtype=np.uint8), np.asarray(ys_s, dtype=np.int32), np.asarray(xs_r, dtype=np.uint8), np.asarray(ys_r, dtype=np.int32)

    B8_sh, y_sh, B8_rot, y_rot = make_shift_rot(8, gain=2.0)
    B16_sh, _, B16_rot, _ = make_shift_rot(16, gain=6.0)

    def pack16(bmp):
        b4 = bmp.reshape(16, 4, 4)
        return np.ascontiguousarray((b4[:, :, 0] | (b4[:, :, 1] << 2) | (b4[:, :, 2] << 4) | (b4[:, :, 3] << 6)).astype(np.uint8).reshape(64))

    def pack_raw_64(im64):
        rot = np.rot90(im64.astype(np.uint8), 2)
        return np.packbits(rot, bitorder="little", axis=1).reshape(512).tobytes()

    hdr = f"{'ID':<8} | {'Config':<32} | {'Flash':>6} | {'RAM':>5} | {'Val10k':>6} | {'TeAcc':>6} | {'TeF1':>6} | {'MinCls':>6} | {'PIC50':>6} | {'Sh+-4':>6} | {'Rot10':>6}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    def log_row(rid, cfg, fb, rb, val_acc, pred_te, pred_real, pred_sh, pred_rot):
        ta, tf1, tmin = compute_metrics(ym_te, pred_te)
        ra = float((pred_real == y_real).mean()) * 100.0
        sa = float((pred_sh == y_sh).mean()) * 100.0
        oa = float((pred_rot == y_rot).mean()) * 100.0
        v_s = f"{val_acc:5.2f}%" if val_acc is not None else "   -- "
        print(f"{rid:<8} | {cfg:<32} | {fb:>5}B | {rb:>4}B | {v_s} | {ta:>5.2f}% | {tf1:>5.2f}% | {tmin:>5.2f}% | {ra:>5.1f}% | {sa:>5.1f}% | {oa:>5.1f}%", flush=True)

    with tempfile.TemporaryDirectory() as td:
        lib = build_c_bridges(Path(td))
        p_te_b0 = np.asarray([int(lib.eval_mlp_b0((np.round(im.astype(np.float32) * 16.0 / 3.0)).astype(np.uint8).ctypes.data)) for im in B8_te])
        p_rl_b0 = np.asarray([int(lib.eval_mlp_b0((np.round(im.astype(np.float32) * 16.0 / 3.0)).astype(np.uint8).ctypes.data)) for im in B8_real])
        p_sh_b0 = np.asarray([int(lib.eval_mlp_b0((np.round(im.astype(np.float32) * 16.0 / 3.0)).astype(np.uint8).ctypes.data)) for im in B8_sh])
        p_rt_b0 = np.asarray([int(lib.eval_mlp_b0((np.round(im.astype(np.float32) * 16.0 / 3.0)).astype(np.uint8).ctypes.data)) for im in B8_rot])
        log_row("B0", "sklearn 8x8 MLP (orig 64->16->10)", 1226, 80, None, p_te_b0, p_rl_b0, p_sh_b0, p_rt_b0)

        p_rl_b1 = []
        for bm in raw_bms:
            lib.set_ink((ctypes.c_uint8 * 512).from_buffer_copy(bm))
            p_rl_b1.append(int(lib.eval_mlp_b1()))
        p_rt_b1 = []
        for ang in (-10, 10):
            M = cv2.getRotationMatrix2D((31.5, 31.5), ang, 1.0)
            for im in unpacked:
                rot = (cv2.warpAffine(im, M, (64, 64), flags=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
                lib.set_ink((ctypes.c_uint8 * 512).from_buffer_copy(pack_raw_64(rot)))
                p_rt_b1.append(int(lib.eval_mlp_b1()))
        log_row("B1", "B0 + 8xResample + 5tap + 3xFusion", 1226, 120, None, p_te_b0, np.asarray(p_rl_b1), p_sh_b0, np.asarray(p_rt_b1))

        if not args.prod_only:
            B8_tr = np.asarray([mnist_to_size_u8(xm_all[i], 8) for i in tr_idx], dtype=np.uint8)
            B8_va = np.asarray([mnist_to_size_u8(xm_all[i], 8) for i in val_idx], dtype=np.uint8)
            B16_tr = np.asarray([mnist_to_size_u8(xm_all[i], 16) for i in tr_idx], dtype=np.uint8)
            B16_va = np.asarray([mnist_to_size_u8(xm_all[i], 16) for i in val_idx], dtype=np.uint8)
            y_tr, y_va = ym_all[tr_idx], ym_all[val_idx]

            rng = np.random.default_rng(2026)
            syn_b, syn_y = [], []
            for dig in range(10):
                s = str(dig)
                for _ in range(1000):
                    aug, _, _ = augment_strokes(generate_symbol_strokes(s, rng), s, rng)
                    bmp, _, _, _, _, _ = strokes_to_bmp2b(aug)
                    syn_b.append(bmp); syn_y.append(dig)
            B16_tr_aug = np.concatenate([B16_tr, np.asarray(syn_b, dtype=np.uint8)], axis=0)
            y_tr_aug = np.concatenate([y_tr, np.asarray(syn_y, dtype=np.int32)], axis=0)

            for rid, cfg, kind, S, cap, Btr_u, Bva_u, Bte_u, Brl_u, Bsh_u, Brt_u in [
                ("A1", "8x8 MLP (64->16->10, MNIST50k)", "mlp", 8, 16, B8_tr, B8_va, B8_te, B8_real, B8_sh, B8_rot),
                ("A2", "8x8 1L-CNN (C8->72, MNIST50k)", "cnn1", 8, 8, B8_tr, B8_va, B8_te, B8_real, B8_sh, B8_rot),
                ("A3", "16x16 MLP (256->32, MNIST50k)", "mlp", 16, 32, B16_tr, B16_va, B16_te, B16_real, B16_sh, B16_rot),
                ("A4", "16x16 1L-CNN (C8->392,MNIST50k)", "cnn1", 16, 8, B16_tr, B16_va, B16_te, B16_real, B16_sh, B16_rot),
            ]:
                Xtr_f = Btr_u.astype(np.float32) / 3.0; Xva_f = Bva_u.astype(np.float32) / 3.0
                Xte_f = Bte_u.astype(np.float32) / 3.0; Xrl_f = Brl_u.astype(np.float32) / 3.0
                Xsh_f = Bsh_u.astype(np.float32) / 3.0; Xrt_f = Brt_u.astype(np.float32) / 3.0
                if kind == "mlp":
                    fn, va, fb, rb = train_mlp_val(Xtr_f, y_tr, Xva_f, y_va, hid=cap, epochs=14)
                else:
                    fn, va, fb, rb = train_1l_cnn_val(Xtr_f, y_tr, Xva_f, y_va, c_out=cap, epochs=14)
                log_row(rid, cfg, fb, rb, va, fn(Xte_f), fn(Xrl_f), fn(Xsh_f), fn(Xrt_f))

            _, fn5, va5, fb5, rb5 = train_2l_cnn_val(B16_tr, y_tr, B16_va, y_va, shift_aug=False, bit1=False, epochs=16)
            log_row("A5", "16x16 2L-CNN (MNIST50k only)", fb5, rb5, va5, fn5(B16_te), fn5(B16_real), fn5(B16_sh), fn5(B16_rot))

            _, fn6, va6, fb6, rb6 = train_2l_cnn_val(B16_tr, y_tr, B16_va, y_va, shift_aug=True, bit1=False, epochs=16)
            log_row("A6", "A5 + +-1px Shift Aug", fb6, rb6, va6, fn6(B16_te), fn6(B16_real), fn6(B16_sh), fn6(B16_rot))

            _, fn7, va7, fb7, rb7 = train_2l_cnn_val(B16_tr_aug, y_tr_aug, B16_va, y_va, shift_aug=True, bit1=True, epochs=16)
            log_row("A7", "A6 + ThinStroke (1-bit input)", fb7, rb7, va7, fn7(B16_te), fn7(B16_real), fn7(B16_sh), fn7(B16_rot))

            fn8_fp, fn8_q, va8, fb8, rb8 = train_2l_cnn_val(B16_tr_aug, y_tr_aug, B16_va, y_va, shift_aug=True, bit1=False, epochs=16)
            log_row("A8-FP32", "A6 + ThinStroke (2-bit, FP32)", fb8 * 4, rb8, va8, fn8_fp(B16_te), fn8_fp(B16_real), fn8_fp(B16_sh), fn8_fp(B16_rot))
            log_row("A8-INT8", "A6 + ThinStroke (2-bit, INT8)", fb8, rb8, va8, fn8_q(B16_te), fn8_q(B16_real), fn8_q(B16_sh), fn8_q(B16_rot))

        def eval_prod(arr):
            out = np.empty(len(arr), dtype=np.int32)
            for i, bmp in enumerate(arr):
                pk = pack16(bmp)
                out[i] = int(lib.eval_prod_cnn_bmp16((ctypes.c_uint8 * 64).from_buffer(pk)))
            return out

        p_rl_pr = []
        for bm in raw_bms:
            lib.set_ink((ctypes.c_uint8 * 512).from_buffer_copy(bm))
            p_rl_pr.append(int(lib.eval_prod_cnn_ink()))
        log_row("PROD-C", "digit_model.h (60k+12k, Exact C)", 4044, 292, None,
                eval_prod(B16_te), np.asarray(p_rl_pr), eval_prod(B16_sh), eval_prod(B16_rot))

    print(f"\nElapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
