"""
Train & export PIC18F4520 v22 Dual-512d + 2-Layer ResMLP face recognition weights (/face.X/f.h):
  - Branch 1 (256d): Center-Weighted Oval 5x5 d=2 edges (64 x 4x4 CellNorm)
  - Branch 2 (256d): 0-Mult 3x3 Bit-LBP texture (256d histogram over 4x4 grid)
  - Head: 2-Layer INT8 ResMLP (512 -> 24 -> 24, skip=144) trained without YuNet using pure INTER_NEAREST
Exports exact integer OVAL_XLO[44] and OVAL21_XLO[21] tables into f.h so Python
and PIC18 C are 100% bit-for-bit identical (legacy Glance helpers retained for compatibility).
"""
import argparse
import math
import tarfile
from pathlib import Path
import cv2
import numpy as np

import retrain_v11
from retrain_v11 import load_olivetti, DATASET_DIR, PIC
from bench_48x48_kernels import apply_8_edges
from sensitivity_sweep import fit_lda_general

# Exact symmetric integer ellipse tables shared with PIC18 C (no float rounding skew)
_YY44, _XX44 = np.mgrid[0:44, 0:44]
OVAL44_BIN = ((((_XX44 - 21.5) / 20.0) ** 2 + ((_YY44 - 21.5) / 23.0) ** 2) <= 1.0)
OVAL44_XLO = []
for _y in range(44):
    xs = np.where(OVAL44_BIN[_y])[0]
    OVAL44_XLO.append(int(xs[0]) if len(xs) else 22)

# Build OVAL44_U8 strictly from OVAL44_XLO[y]..43-OVAL44_XLO[y] for exact C parity
OVAL44_MASK = np.zeros((44, 44, 1), dtype=np.int32)
for _y, _xlo in enumerate(OVAL44_XLO):
    if _xlo <= 21:
        OVAL44_MASK[_y, _xlo:44 - _xlo, 0] = 1

_YY21, _XX21 = np.mgrid[0:21, 0:21]
OVAL21_BIN = ((((_XX21 - 10.0) / 8.0) ** 2 + ((_YY21 - 10.0) / 9.5) ** 2) <= 1.0)
OVAL21_XLO = []
for _y in range(21):
    xs = np.where(OVAL21_BIN[_y])[0]
    OVAL21_XLO.append(int(xs[0]) if len(xs) else 11)

OVAL21_MASK = np.zeros((21, 21, 1), dtype=np.int32)
for _y, _xlo in enumerate(OVAL21_XLO):
    if _xlo <= 10:
        OVAL21_MASK[_y, _xlo:21 - _xlo, 0] = 1


def _cell_norm_4x4(cells16, cw_center=False):
    """Exact integer per-cell L2 normalization (eps=16), optional 2x center weighting."""
    out = np.empty_like(cells16, dtype=np.int32)
    for ci in range(16):
        cn = math.isqrt(int(np.dot(cells16[ci], cells16[ci]))) + 16
        out[ci] = np.clip((cells16[ci] * 64) // cn, 0, 127)
    if cw_center:
        out[[5, 6, 9, 10], :] = np.clip(out[[5, 6, 9, 10], :] * 2, 0, 127)
    return out


def extract_focus_48(y48):
    """v21 Dual 512d (5x5 d=2 4x4x16 CW 256d + Bit-LBP 3x3 4x4x16 256d)."""
    p = (np.asarray(y48, dtype=np.uint8) >> 1).astype(np.int32)
    # Branch 1 (256d): 5x5 d=2 edges >> 1 -> 4x4x16 >> 7 -> CellNorm(eps=16) -> inner 2x2 x2
    resp2 = apply_8_edges(
        p[0:44, 0:44], p[0:44, 2:46], p[0:44, 4:48],
        p[2:46, 0:44], p[2:46, 2:46], p[2:46, 4:48],
        p[4:48, 0:44], p[4:48, 2:46], p[4:48, 4:48],
    )
    ch2 = np.empty((44, 44, 16), dtype=np.int32)
    ch2[:, :, 0::2] = np.maximum(resp2, 0) >> 1
    ch2[:, :, 1::2] = np.maximum(-resp2, 0) >> 1
    ch2 *= OVAL44_MASK
    pool4 = np.clip(ch2.reshape(4, 11, 4, 11, 16).sum(axis=(1, 3)) >> 7, 0, 127).astype(np.int64)
    out4 = _cell_norm_4x4(pool4.reshape(16, 16), cw_center=True)

    # Branch 2 (256d): Bit-LBP 3x3 (0 multiplications, clockwise nbr >= c / < c) -> 4x4x16 -> CellNorm
    c = p[2:46, 2:46]
    nbrs = (
        p[1:45, 1:45], p[1:45, 2:46], p[1:45, 3:47], p[2:46, 3:47],
        p[3:47, 3:47], p[3:47, 2:46], p[3:47, 1:45], p[2:46, 1:45],
    )
    ch_lbp = np.empty((44, 44, 16), dtype=np.int32)
    for k, nb in enumerate(nbrs):
        ge = (nb >= c)
        ch_lbp[:, :, 2 * k] = ge.astype(np.int32)
        ch_lbp[:, :, 2 * k + 1] = (~ge).astype(np.int32)
    ch_lbp *= OVAL44_MASK
    pool_lbp = ch_lbp.reshape(4, 11, 4, 11, 16).sum(axis=(1, 3)).astype(np.int64)
    out_lbp = _cell_norm_4x4(pool_lbp.reshape(16, 16), cw_center=False)
    return np.concatenate([out4.reshape(256), out_lbp.reshape(256)])


def extract_glance_24(y24):
    """v19 Glance 24x24 -> 144d: Oval 3x3 edges -> 3x3x16 CellNorm (exact uint16 sum >> 7)."""
    p = (np.asarray(y24, dtype=np.uint8) >> 1).astype(np.int32)
    resp = apply_8_edges(
        p[0:21, 0:21], p[0:21, 1:22], p[0:21, 2:23],
        p[1:22, 0:21], p[1:22, 1:22], p[1:22, 2:23],
        p[2:23, 0:21], p[2:23, 1:22], p[2:23, 2:23],
    )
    ch16 = np.empty((21, 21, 16), dtype=np.int32)
    ch16[:, :, 0::2] = np.maximum(resp, 0)
    ch16[:, :, 1::2] = np.maximum(-resp, 0)
    ch16 *= OVAL21_MASK
    pool = np.clip(ch16.reshape(3, 7, 3, 7, 16).sum(axis=(1, 3)) >> 7, 0, 127).astype(np.int64)
    cells = pool.reshape(9, 16)
    out = np.empty_like(cells, dtype=np.int32)
    for ci in range(9):
        cn = math.isqrt(int(np.dot(cells[ci], cells[ci]))) + 16
        out[ci] = np.clip((cells[ci] * 64) // cn, 0, 127)
    return out.reshape(144)


def pic18_embed(vec, w_int8, b_int32, w2_int8=None, b2_int32=None, w2_skip=0):
    """Exact PIC18 integer embedding projection (v21 linear or v22 ResMLP) + L2 norm."""
    v = np.asarray(vec, dtype=np.int64)
    n = max(1, math.isqrt(int(np.dot(v, v))))
    proj = (v @ w_int8.astype(np.int64) - ((b_int32.astype(np.int64) * n) >> 8)) >> 4
    if w2_int8 is not None and b2_int32 is not None:
        h1 = np.maximum(0, proj)
        acc = (
            proj * int(w2_skip)
            + (h1 @ w2_int8.astype(np.int64))
            + ((b2_int32.astype(np.int64) * n) >> 8)
        )
        proj = acc >> 7
    sh = 0
    ma = int(np.max(np.abs(proj)))
    while (ma >> sh) > 13000:
        sh += 1
    proj = proj >> sh
    no = max(1, math.isqrt(int(np.dot(proj, proj))))
    return np.clip(np.trunc((proj * 120) / no), -127, 127).astype(np.int8)


def fit_glance_ridge(X_glance, X_focus, wf_q, bf_q, lam=0.05):
    """Fit Ridge mapping 144d Glance -> Focus 24D integer embedding space."""
    # Exact Focus L2-normalized target vectors in [-1, 1]
    T = np.asarray([pic18_embed(xf, wf_q, bf_q).astype(np.float64) / 120.0 for xf in X_focus])
    Xg = X_glance.astype(np.float64)
    Xg = Xg / np.maximum(1e-8, np.linalg.norm(Xg, axis=1, keepdims=True))
    mu_g = Xg.mean(axis=0)
    mu_t = T.mean(axis=0)
    Xc = Xg - mu_g
    Tc = T - mu_t
    d = Xc.shape[1]
    Wg = np.linalg.solve(Xc.T @ Xc + lam * len(Xc) * np.eye(d), Xc.T @ Tc)
    sc = 127.0 / max(1e-8, np.abs(Wg).max())
    wg_q = np.clip(np.rint(Wg * sc), -127, 127).astype(np.int8)
    # Match PIC18 proj = u @ wg_q - bg_q/256  <=>  sc * ((u - mu_g) @ Wg + mu_t)
    bg_q = np.rint(256.0 * (mu_g @ wg_q.astype(np.float64) - sc * mu_t)).astype(np.int32)
    return wg_q, bg_q


def eval_split_focus(test_pairs, wf, bf, name, w2=None, b2=None, w2_skip=0):
    """Evaluate v21/v22 Focus recognition on enroll->probe pairs."""
    e_f_en = np.asarray([pic18_embed(extract_focus_48(im), wf, bf, w2, b2, w2_skip).astype(np.int32) for _, im in test_pairs[0]])
    y_en = np.asarray([cid for cid, _ in test_pairs[0]])
    ok_f = ok_open = tot = 0
    for cid, im48 in test_pairs[1]:
        ef = pic18_embed(extract_focus_48(im48), wf, bf, w2, b2, w2_skip).astype(np.int32)
        dots = e_f_en @ ef
        order = np.argsort(-dots)
        pred = int(y_en[int(order[0])])
        best_d = int(dots[order[0]])
        sec_d = int(dots[order[1]]) if len(order) > 1 else 0
        pct = min(100, best_d // 144) if best_d > 0 else 0
        gap = (best_d - sec_d) // 144
        ok_f += int(pred == cid)
        ok_open += int(pred == cid and pct >= 56 and gap >= 5)
        tot += 1
    print(f"  {name:18s}: Focus {wf.shape[0]}d={100*ok_f/tot:5.1f}% | OpenSet={100*ok_open/tot:5.1f}% (n={tot})")


def train_resmlp_24(Xs, ys, X_real, y_real, epochs=35, lr=0.02, wd=2e-3, scale=14.0):
    """Train LDA-initialized 512->24(ReLU)->24 Residual MLP with Cosine-Softmax and quantize to INT8."""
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
    return w1_q, b1_q, w2_q, b2_q, w2_skip


def export_fh_v20(path: Path, wf_q, bf_q, w2_q=None, b2_q=None, w2_skip=0):
    assert wf_q.ndim == 2 and wf_q.shape[1] == 24 and wf_q.shape[0] in (320, 512) and bf_q.shape == (24,)
    in_dim = int(wf_q.shape[0])
    with open(path, "w") as f:
        f.write("#ifndef FACE_EMBED_H\n#define FACE_EMBED_H\n#include <stdint.h>\n")
        f.write(f"#define EMB_IN_DIM {in_dim}\n#define EMB_OUT_DIM 24\n")
        f.write("#define PAIRS 8\n#define FIXED_EDGES 1\n")
        if w2_q is not None and b2_q is not None:
            f.write(f"#define HAS_RESMLP 1\n#define W2_SKIP {int(w2_skip)}\n")
        f.write("\nconst uint8_t OVAL_XLO[44] = {\n    ")
        f.write(",".join(str(x) for x in OVAL44_XLO))
        f.write("\n};\n\n")
        f.write("const int32_t B_EMB[24] = {\n    ")
        f.write(",".join(str(int(x)) for x in bf_q))
        f.write("\n};\n")
        f.write(f"const int8_t W_EMB_T[{in_dim}][24] = {{\n")
        for row in wf_q:
            f.write("    {" + ",".join(str(int(x)) for x in row) + "},\n")
        f.write("};\n")
        if w2_q is not None and b2_q is not None:
            f.write("\nconst int32_t B2_EMB[24] = {\n    ")
            f.write(",".join(str(int(x)) for x in b2_q))
            f.write("\n};\n")
            f.write("const int8_t W2_EMB[24][24] = {\n")
            for row in w2_q:
                f.write("    {" + ",".join(str(int(x)) for x in row) + "},\n")
            f.write("};\n")
        f.write("#endif\n")


def synth_face_25d_view(face_gray: np.ndarray, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0,
                        light_xy=(0.0, 0.0), glare=0.0, gamma=1.0, out_size=128) -> np.ndarray:
    """
    2.5D ellipsoidal head rotation + 3D surface-normal Lambertian indoor lighting + optional glare.
    Preserves natural facial curvature during small head turns (+/-12 deg yaw, +/-8 deg pitch).
    """
    s = int(out_size)
    src = cv2.resize(face_gray, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    g = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    u, v = np.meshgrid(g, g)
    z = np.sqrt(np.clip(1.0 - 0.50 * (u * u) - 0.30 * (v * v), 0.08, 1.0))

    cr, sr = np.cos(-np.deg2rad(roll_deg)), np.sin(-np.deg2rad(roll_deg))
    u1 = cr * u - sr * v
    v1 = sr * u + cr * v

    cp, sp = np.cos(-np.deg2rad(pitch_deg)), np.sin(-np.deg2rad(pitch_deg))
    v2 = cp * v1 - sp * z
    z2 = sp * v1 + cp * z

    cy, sy = np.cos(-np.deg2rad(yaw_deg)), np.sin(-np.deg2rad(yaw_deg))
    us = cy * u1 + sy * z2
    vs = v2

    map_x = ((us + 1.0) * 0.5 * (s - 1)).astype(np.float32)
    map_y = ((vs + 1.0) * 0.5 * (s - 1)).astype(np.float32)
    warped = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    lx, ly = float(light_xy[0]), float(light_xy[1])
    if abs(lx) > 1e-4 or abs(ly) > 1e-4 or glare > 1e-4:
        nx, ny, nz = 0.50 * us, 0.30 * vs, np.maximum(0.28, z)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx /= nlen; ny /= nlen; nz /= nlen
        llen = np.sqrt(lx * lx + ly * ly + 1.0)
        cdot = np.clip((nx * lx + ny * ly + nz) / llen, 0.1, 1.0)
        shade = 0.72 + 0.28 * (cdot / np.maximum(0.35, nz))
        inner = (u * u + v * v) <= 0.72
        shade /= max(0.2, float(shade[inner].mean()))
        warped = warped * shade
        if glare > 1e-4:
            spec = np.exp(-(((u - lx * 0.45) ** 2 + (v - ly * 0.45 + 0.15) ** 2) / 0.18))
            warped = warped + (glare * 255.0) * spec

    if abs(gamma - 1.0) > 1e-3:
        f = np.clip(warped / 255.0, 1e-4, 1.0)
        warped = np.power(f, gamma) * 255.0
    return np.clip(warped, 0, 255).astype(np.uint8)


def load_scut_asian(scut_dir: Path, max_imgs=800):
    """Load SCUT-FBP5500 East Asian young-adult faces (350x350) with centered crop."""
    if not scut_dir.exists():
        return []
    imgs = []
    for p in sorted(scut_dir.glob("*.jpg"))[:max_imgs]:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape[:2]
        if h >= 320 and w >= 320:
            imgs.append(im[42:318, 42:318])
        else:
            imgs.append(im)
    return imgs


def _shift_scale_48(y48, dx=0.0, dy=0.0, scale=1.0):
    """Apply crop-box shift and scale jitter on a 48x48 frame."""
    mat = np.float32([[scale, 0, 24.0 * (1.0 - scale) + dx], [0, scale, 24.0 * (1.0 - scale) + dy]])
    return cv2.warpAffine(y48, mat, (48, 48), borderMode=cv2.BORDER_REPLICATE)


def _add_synth_glasses_48(im48, rng):
    """Overlay thin/medium eyeglass frames across the eye band to regularize against eyewear."""
    out = im48.copy()
    thick = int(rng.choice([1, 2]))
    col = int(rng.integers(15, 65))
    y_eye = int(rng.integers(15, 22))
    h_box = int(rng.integers(7, 11))
    w_box = int(rng.integers(11, 15))
    cv2.rectangle(out, (7, y_eye - h_box // 2), (7 + w_box, y_eye + h_box // 2), col, thick)
    cv2.rectangle(out, (40 - w_box, y_eye - h_box // 2), (40, y_eye + h_box // 2), col, thick)
    cv2.line(out, (7 + w_box, y_eye), (40 - w_box, y_eye), col, 1)
    return out


def make_light_indoor_augs(face_gray, rng, n_augs=4):
    """Generate light-indoor-wall (165..240) + 2.5D small head turn + gentle light + crop-box jitter."""
    s = 128
    face128 = cv2.resize(face_gray, (s, s), interpolation=cv2.INTER_LINEAR)
    xx_r = np.linspace(-1.0, 1.0, 176, dtype=np.float32)[None, :]
    yy_r = np.linspace(-1.0, 1.0, 176, dtype=np.float32)[:, None]
    _yy, _xx = np.mgrid[0:s, 0:s]
    _r = np.sqrt(((_xx - 63.5) / 50.0) ** 2 + ((_yy - 63.5) / 58.0) ** 2)
    alpha_mask = np.clip((1.08 - _r) / 0.28, 0.0, 1.0).astype(np.float32)

    out = []
    for _ in range(n_augs):
        wall_base = float(rng.uniform(165.0, 238.0))
        wgx, wgy = float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.12, 0.12))
        wall = np.clip(wall_base * (1.0 + wgx * xx_r + wgy * yy_r), 120, 252)

        im = cv2.flip(face128, 1) if rng.random() < 0.5 else face128.copy()
        f = synth_face_25d_view(
            im,
            yaw_deg=float(rng.uniform(-10.0, 10.0)),
            pitch_deg=float(rng.uniform(-6.0, 6.0)),
            roll_deg=float(rng.uniform(-5.0, 5.0)),
            light_xy=(float(rng.uniform(-0.55, 0.55)), float(rng.uniform(-0.45, 0.30))),
            glare=float(rng.uniform(0.0, 0.06)) if rng.random() < 0.3 else 0.0,
            gamma=float(rng.uniform(0.84, 1.20)),
            out_size=s,
        ).astype(np.float32)
        f = np.clip(f * rng.uniform(0.88, 1.14) + rng.uniform(-12, 12), 0, 255)

        patch = wall[24:152, 24:152]
        wall[24:152, 24:152] = f * alpha_mask + patch * (1.0 - alpha_mask)
        canvas = wall.astype(np.uint8)

        side = int(round(128.0 / rng.uniform(0.88, 1.12)))
        dx = int(round(rng.uniform(-8.0, 8.0)))
        dy = int(round(rng.uniform(-8.0, 8.0)))
        x0 = max(0, min(176 - side, 88 + dx - side // 2))
        y0 = max(0, min(176 - side, 88 + dy - side // 2))
        out.append(canvas[y0:y0 + side, x0:x0 + side])
    return out


def main():
    oliv = load_olivetti(DATASET_DIR / "olivettifaces.mat")
    scut_imgs = load_scut_asian(DATASET_DIR / "scut_asian", max_imgs=800)
    use_scut = len(scut_imgs) >= 300

    def to_y48(im):
        h, w = im.shape[:2]
        s = min(h, w)
        sq = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        return cv2.resize(sq, (48, 48), interpolation=cv2.INTER_NEAREST)

    lfw = {}
    lfw_multi = {}
    bgs = []
    with tarfile.open(DATASET_DIR / "lfw-funneled.tgz", "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        counts = {}
        for m in members:
            p = Path(m.name).parent.name
            counts[p] = counts.get(p, 0) + 1
        valid = set(sorted([p for p, c in counts.items() if c >= 4], key=lambda p: -counts[p])[:320])
        valid_260 = set(sorted([p for p, c in counts.items() if c >= 4], key=lambda p: -counts[p])[:260])
        for m in members:
            p = Path(m.name).parent.name
            if p not in valid:
                continue
            im = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if not use_scut:
                lfw.setdefault(p, []).append(im)
            if p in valid_260 and len(lfw_multi.get(p, [])) < 10:
                lfw_multi.setdefault(p, []).append(im)
            if len(bgs) < 250:
                bgs.append(im[0:80, 0:80])
                bgs.append(im[170:250, 170:250])

    rng = np.random.default_rng(4520)
    oliv_ids = sorted(oliv.keys())
    oliv_test_ids, oliv_tr_ids = oliv_ids[:15], oliv_ids[15:]

    Xf_l, yl = [], []
    Xf_o, yo = [], []

    def push_crop(crop, Xf, ylist, ci):
        im48 = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_NEAREST)
        Xf.append(extract_focus_48(im48))
        ylist.append(ci)

    scut_test = []
    lfw_en, lfw_pr = [], []
    if use_scut:
        scut_test = scut_imgs[:100]
        scut_tr = scut_imgs[100:]
        for ci, im in enumerate(scut_tr):
            a0 = to_y48(im)
            Xf_l.append(extract_focus_48(a0))
            yl.append(ci)
            for j, aug in enumerate(make_light_indoor_augs(im, rng, n_augs=4)):
                a = cv2.resize(aug, (48, 48), interpolation=cv2.INTER_NEAREST)
                v = _shift_scale_48(
                    a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05)
                )
                v = np.clip(
                    (v.astype(np.float32) - 128.0) * rng.uniform(0.75, 1.18)
                    + 128.0
                    + rng.uniform(-12.0, 12.0),
                    0,
                    255,
                ).astype(np.uint8)
                if j >= 2:
                    v = _add_synth_glasses_48(v, rng)
                Xf_l.append(extract_focus_48(v))
                yl.append(ci)
        src_name = f"{len(scut_tr)} SCUT East Asian 2.5D+Glasses ({len(yl)} samples)"
    else:
        lfw_ids = sorted(lfw.keys())
        rng.shuffle(lfw_ids)
        lfw_test_ids, lfw_tr_ids = lfw_ids[:45], lfw_ids[45:]
        for ci, pid in enumerate(lfw_tr_ids):
            for im in lfw[pid][:7]:
                push_crop(im[58:190, 59:191], Xf_l, yl, ci)
                for _ in range(2):
                    side = int(rng.integers(112, 152))
                    cx, cy = 125 + int(rng.integers(-12, 13)), 124 + int(rng.integers(-12, 13))
                    x0, y0 = max(0, min(250 - side, cx - side // 2)), max(0, min(250 - side, cy - side // 2))
                    c_im = im[y0:y0 + side, x0:x0 + side]
                    if rng.random() < 0.5:
                        c_im = cv2.flip(c_im, 1)
                    c_im = np.clip(c_im.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
                    push_crop(c_im, Xf_l, yl, ci)
        for ci, pid in enumerate(lfw_test_ids[:15]):
            imgs = lfw[pid]
            lfw_en.append((ci, cv2.resize(imgs[0][58:190, 59:191], (48, 48), cv2.INTER_NEAREST)))
            for im in imgs[1:]:
                lfw_pr.append((ci, cv2.resize(im[58:190, 59:191], (48, 48), cv2.INTER_NEAREST)))
        src_name = f"{len(lfw_tr_ids)} LFW ({len(yl)} samples)"

    # Real multi-session/multi-lighting Sw pool: Olivetti (25) + LFW (260) + YaleB (38)
    real_cid = 0
    for pid in oliv_tr_ids:
        for im in oliv[pid]:
            a = to_y48(im)
            Xf_o.append(extract_focus_48(a))
            yo.append(real_cid)
            v = _shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05))
            Xf_o.append(extract_focus_48(v))
            yo.append(real_cid)
        real_cid += 1

    for pid in sorted(lfw_multi.keys()):
        if len(lfw_multi[pid]) < 4:
            continue
        for im in lfw_multi[pid]:
            a = to_y48(im[58:190, 59:191])
            Xf_o.append(extract_focus_48(a))
            yo.append(real_cid)
            v = _shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05))
            Xf_o.append(extract_focus_48(v))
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
                a = to_y48(im)
                Xf_o.append(extract_focus_48(a))
                yo.append(real_cid)
                v = _shift_scale_48(a, rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.05))
                Xf_o.append(extract_focus_48(v))
                yo.append(real_cid)
            real_cid += 1

    Xf_l, yl = np.asarray(Xf_l), np.asarray(yl, np.int32)
    Xf_o, yo = np.asarray(Xf_o), np.asarray(yo, np.int32)
    print(f"Training v22 Dual 512d->24(ReLU)->24 ResMLP on {src_name} + {len(yo)} Real Multi-Session samples...")
    wf_q, bf_q, w2_q, b2_q, w2_skip = train_resmlp_24(Xf_l, yl, Xf_o, yo)

    enroll_ep, probe_ep = [], []
    enroll_cb, probe_cb = [], []
    for ci, pid in enumerate(oliv_test_ids):
        imgs = oliv[pid]
        enroll_ep.append((ci, to_y48(imgs[0])))
        for im in imgs[1:]:
            probe_ep.append((ci, to_y48(im)))
        w_bg = np.full((120, 120), 230, dtype=np.uint8)
        w_bg[20:100, 20:100] = cv2.resize(imgs[0], (80, 80))
        enroll_cb.append((ci, cv2.resize(w_bg[12:108, 12:108], (48, 48), cv2.INTER_NEAREST)))
        for j, im in enumerate(imgs[1:6]):
            bg = (cv2.resize(bgs[(ci * 7 + j) % len(bgs)], (120, 120)) * 0.45).astype(np.uint8)
            bg[20:100, 20:100] = cv2.resize(im, (80, 80))
            probe_cb.append((ci, cv2.resize(bg[12:108, 12:108], (48, 48), cv2.INTER_NEAREST)))

    print("\nFinal Unseen Verification:")
    if use_scut:
        scut_en = [(ci, to_y48(im)) for ci, im in enumerate(scut_test[:20])]
        scut_pr = []
        for ci, im in enumerate(scut_test[:20]):
            for aug in make_light_indoor_augs(im, rng, n_augs=3):
                scut_pr.append((ci, cv2.resize(aug, (48, 48), interpolation=cv2.INTER_NEAREST)))
        eval_split_focus((scut_en, scut_pr), wf_q, bf_q, "SCUT-20 Asian 2.5D", w2_q, b2_q, w2_skip)
    else:
        eval_split_focus((lfw_en, lfw_pr), wf_q, bf_q, "LFW-15 Unseen", w2_q, b2_q, w2_skip)
    eval_split_focus((enroll_ep, probe_ep), wf_q, bf_q, "Olivetti Expr/Pose", w2_q, b2_q, w2_skip)
    eval_split_focus((enroll_cb, probe_cb), wf_q, bf_q, "Olivetti CrossBG", w2_q, b2_q, w2_skip)

    out_fh = PIC / "f.h"
    export_fh_v20(out_fh, wf_q, bf_q, w2_q, b2_q, w2_skip)
    print(f"\nExported v22 512d+ResMLP weights & OVAL tables to {out_fh}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train & export PIC18F4520 v22 512d->24->24 ResMLP weights (f.h)")
    ap.add_argument("--dataset-dir", type=Path, default=None, help="Path to dataset/ folder (or set FACE_DATASET_DIR)")
    args = ap.parse_args()
    if args.dataset_dir is not None:
        DATASET_DIR = args.dataset_dir
        retrain_v11.DATASET_DIR = args.dataset_dir
    main()
