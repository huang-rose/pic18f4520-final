import argparse
import math
import os
import re
import struct
import time
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import serial
from oneshot_finetune import generate_4shot_id_views

REPO_ROOT = Path(__file__).resolve().parent.parent
PORT = os.environ.get("PIC18_PORT", "/dev/cu.usbserial-1130")
SIM_MODE = False
SIM_SLOTS = 20
BAUD = 115200
BAUD_V10 = 38400
FIXED_ZOOM = 1.7  # 鎖定單一倍率，等效定焦鏡頭的光學視角
SENSOR_N = 48     # 輸出 48x48，把 2x2 抗鋸齒降採樣交給 PIC18
FRAME_N = 24
DISPLAY_N = 360
PICO_CONF_TH = 55     # Stage-1 定位信心門檻 (0..100)，達標才觸發 Stage-2 48x48 辨識
PICO_FAST_CONF = 65   # Haar 群聚鎖定 (>=65%) 立刻觸發 Stage-2，不需等下一幀
BOX_PAD = 0.0         # 維持完整 Haar 框不內縮，避免切掉下巴／嘴巴

CMD_PING    = 0xA0
CMD_TRAIN   = 0xA1
CMD_PREDICT = 0xA2
CMD_RESET   = 0xA3
CMD_LOCATE  = 0xA4

TRAIN14, PREDICT14 = 0xA6, 0xA7
TRAIN48, PREDICT48, PREDICT48_FULL = 0xA8, 0xA9, 0xAA
TRAIN48_V12, PREDICT48_V12, CMD_GLANCE = 0xAB, 0xAC, 0xAD
CMD_SCORES = 0xAE
SAMPLES14 = [2,4,5,6,8,9,11,12,14,15,17,18,19,21]
SAMPLES14_INNER = list(range(5, 19))  # ROI_OFFSET=4 + CROP14_LUT[1] (1..14) -> inner face [5..18]

def crop14(gray):
    return gray[np.ix_(SAMPLES14,SAMPLES14)]

def crop14_inner(gray):
    return gray[np.ix_(SAMPLES14_INNER, SAMPLES14_INNER)]

GUIDE_BOX_FRAC = 0.72

def crop_guide_box(square_bgr, frac=GUIDE_BOX_FRAC):
    """Crop the centered manual face-guide square from a square camera frame."""
    h, w = square_bgr.shape[:2]
    side = max(SENSOR_N, int(round(min(h, w) * frac)))
    x0 = max(0, (w - side) // 2)
    y0 = max(0, (h - side) // 2)
    return square_bgr[y0:y0 + side, x0:x0 + side], (x0, y0, side)

def apply_face_guide_overlay(disp_bgr, frac=GUIDE_BOX_FRAC, accent_bgr=(156, 214, 72)):
    """Darken outside PIC18-matching oval and draw eye/nose/mouth alignment guides."""
    out = disp_bgr.copy()
    h, w = out.shape[:2]
    side = max(SENSOR_N, int(round(min(h, w) * frac)))
    x0, y0 = (w - side) // 2, (h - side) // 2
    cx, cy = x0 + side // 2, y0 + side // 2
    rx = max(8, int(round(side * 20.0 / 44.0)))
    ry = max(8, int(round(side * 23.0 / 44.0)))

    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(oval_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    outside = (oval_mask == 0)
    out[outside] = np.clip(out[outside].astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

    cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, accent_bgr, 2, cv2.LINE_AA)
    y_eye = int(round(y0 + 0.38 * side))
    eye_span = int(round(rx * 0.72))
    cv2.line(out, (cx - eye_span, y_eye), (cx + eye_span, y_eye), accent_bgr, 1, cv2.LINE_AA)
    cv2.line(out, (cx, int(round(y0 + 0.28 * side))), (cx, int(round(y0 + 0.64 * side))), accent_bgr, 1, cv2.LINE_AA)
    y_mouth = int(round(y0 + 0.73 * side))
    m_span = int(round(rx * 0.32))
    cv2.line(out, (cx - m_span, y_mouth), (cx + m_span, y_mouth), accent_bgr, 1, cv2.LINE_AA)

    blen = max(10, side // 10)
    x1, y1 = x0 + side, y0 + side
    for px, py, dx, dy in [
        (x0, y0, blen, blen), (x1, y0, -blen, blen),
        (x0, y1, blen, -blen), (x1, y1, -blen, -blen),
    ]:
        cv2.line(out, (px, py), (px + dx, py), accent_bgr, 2, cv2.LINE_AA)
        cv2.line(out, (px, py), (px, py + dy), accent_bgr, 2, cv2.LINE_AA)
    return out

def crop_fixed_fov(frame_bgr, mirror=True):
    # 1. 硬體鏡像（等效 CMOS 感測器 Mirror 暫存器）
    f = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
    # 2. 固定光學視角＋中央開窗（等效定焦鏡頭 + Windowing）
    h, w = f.shape[:2]
    side = max(SENSOR_N, int(round(min(h, w) / FIXED_ZOOM)))
    x0, y0 = max(0, (w - side) // 2), max(0, (h - side) // 2)
    return f[y0:y0 + side, x0:x0 + side]

def crop_imported_view(frame_bgr, zoom=1.0, dx=0.0, dy=0.0):
    h, w = frame_bgr.shape[:2]
    side = max(SENSOR_N, int(round(min(h, w) / max(0.5, float(zoom)))))
    x0 = int(round((w - side) / 2.0 - dx))
    y0 = int(round((h - side) / 2.0 - dy))
    top = max(0, -y0)
    left = max(0, -x0)
    bottom = max(0, (y0 + side) - h)
    right = max(0, (x0 + side) - w)
    if top or bottom or left or right:
        padded = cv2.copyMakeBorder(frame_bgr, top, bottom, left, right, cv2.BORDER_REPLICATE)
        return padded[y0 + top:y0 + top + side, x0 + left:x0 + left + side]
    return frame_bgr[y0:y0 + side, x0:x0 + side]

def remove_bg_white(roi_bgr):
    n = 80
    small = cv2.resize(roi_bgr, (n, n), interpolation=cv2.INTER_AREA)
    mask = np.full((n, n), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[:6, :6] = cv2.GC_BGD
    mask[:6, -6:] = cv2.GC_BGD
    cv2.ellipse(mask, (n // 2, int(n * 0.48)), (int(n * 0.34), int(n * 0.42)), 0, 0, 360, int(cv2.GC_PR_FGD), -1)
    cv2.ellipse(mask, (n // 2, int(n * 0.98)), (int(n * 0.44), int(n * 0.28)), 0, 0, 360, int(cv2.GC_PR_FGD), -1)
    cv2.ellipse(mask, (n // 2, int(n * 0.48)), (int(n * 0.18), int(n * 0.22)), 0, 0, 360, int(cv2.GC_FGD), -1)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return roi_bgr
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg = cv2.GaussianBlur(fg, (5, 5), 0)
    fg_full = cv2.resize(fg, (roi_bgr.shape[1], roi_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
    out = roi_bgr.astype(np.float32) * fg_full + 245.0 * (1.0 - fg_full)
    return np.clip(out, 0, 255).astype(np.uint8)

def capture_sensor_48x48(frame_bgr, mirror=True):
    roi = crop_fixed_fov(frame_bgr, mirror=mirror)
    # 3. 跳點子採樣（等效 VarioPixel，不提供 PC 端 INTER_AREA 抗鋸齒）
    sub = cv2.resize(roi, (SENSOR_N, SENSOR_N), interpolation=cv2.INTER_NEAREST)
    # 4. 單純取 Y 亮度通道（等效單色感測器或 YUV 只讀 Y）
    return cv2.cvtColor(sub, cv2.COLOR_BGR2YUV)[:, :, 0]

def pic18_downsample_24(y48):
    # 與 PIC18 rx_frame() 完全一致：2x2 加總後 >> 3，值域 0..127
    y = y48.astype(np.uint16).reshape(FRAME_N, 2, FRAME_N, 2)
    return (y.sum(axis=(1, 3)) >> 3).astype(np.uint8)

def _load_pic18_weights():
    fh = REPO_ROOT / "firmware" / "face.X" / "f.h"
    if not fh.exists():
        return None, None, None, None, None, 0
    txt = fh.read_text()
    m_b = re.search(r"B_EMB\[24\]\s*=\s*\{([^}]*)\}", txt)
    m_w = re.search(r"W_EMB_T\[(\d+)\]\[24\]\s*=\s*\{(.*?)\};", txt, re.S)
    if not m_b or not m_w:
        return None, None, None, None, None, 0
    in_dim = int(m_w.group(1))
    b = np.array([int(x) for x in re.findall(r"-?\d+", m_b.group(1))], dtype=np.int64)
    w = np.array([int(x) for x in re.findall(r"-?\d+", m_w.group(2))], dtype=np.int64).reshape(in_dim, 24)
    oval_mask = None
    m_ov = re.search(r"OVAL_XLO\[44\]\s*=\s*\{([^}]*)\}", txt)
    if m_ov:
        xlo = [int(x) for x in re.findall(r"\d+", m_ov.group(1))]
        if len(xlo) == 44:
            oval_mask = np.zeros((44, 44, 1), dtype=np.int32)
            for ry, xl in enumerate(xlo):
                if xl <= 21:
                    oval_mask[ry, xl:44 - xl, 0] = 1
    w2 = b2 = None
    w2_skip = 0
    m_skip = re.search(r"#define\s+W2_SKIP\s+(-?\d+)", txt)
    m_b2 = re.search(r"B2_EMB\[24\]\s*=\s*\{([^}]*)\}", txt)
    m_w2 = re.search(r"W2_EMB\[24\]\[24\]\s*=\s*\{(.*?)\};", txt, re.S)
    if m_skip and m_b2 and m_w2:
        w2_skip = int(m_skip.group(1))
        b2 = np.array([int(x) for x in re.findall(r"-?\d+", m_b2.group(1))], dtype=np.int64)
        w2 = np.array([int(x) for x in re.findall(r"-?\d+", m_w2.group(1))], dtype=np.int64).reshape(24, 24)
    return b, w, oval_mask, w2, b2, w2_skip

_B_EMB, _W_EMB_T, _OVAL44_MASK, _W2_EMB, _B2_EMB, _W2_SKIP = _load_pic18_weights()

def _edges_3x3(a, b, c, d, e, f, g, h, i):
    total = a + b + c + d + e + f + g + h + i
    return np.stack([
        c - a + 2 * (f - d) + i - g,
        g + 2 * h + i - a - 2 * b - c,
        d - b + 2 * (g - c) + h - f,
        2 * (i - a) + h + f - b - d,
        9 * e - total,
        3 * (b + e + h) - total,
        3 * (d + e + f) - total,
        c + g - a - i,
    ], axis=-1)


def _crelu_cell_norm(resp, shift_r, grid, clip_max, cw_center=False):
    ch16 = np.empty((44, 44, 16), dtype=np.int32)
    ch16[:, :, 0::2] = np.maximum(resp, 0) >> shift_r
    ch16[:, :, 1::2] = np.maximum(-resp, 0) >> shift_r
    if _OVAL44_MASK is not None:
        ch16 *= _OVAL44_MASK
    cell_sz = 44 // grid
    shift_q = 7 if grid == 4 else 6
    pool_raw = np.clip(
        ch16.reshape(grid, cell_sz, grid, cell_sz, 16).sum(axis=(1, 3)) >> shift_q,
        0, clip_max,
    ).astype(np.int64)
    cells = pool_raw.reshape(grid * grid, 16)
    norm_cells = np.empty_like(cells)
    for ci in range(cells.shape[0]):
        cn = math.isqrt(int(np.dot(cells[ci], cells[ci]))) + 16
        norm_cells[ci] = np.clip((cells[ci] * 64) // cn, 0, clip_max)
    if cw_center and _OVAL44_MASK is not None:
        norm_cells[[5, 6, 9, 10], :] = np.clip(norm_cells[[5, 6, 9, 10], :] * 2, 0, clip_max)
    return norm_cells


def pic18_pipeline_stages(y48):
    # Stage 1: 24x24 thumbnail for OLED & flat-wall check
    g24 = pic18_downsample_24(y48)
    # Stage 2: v21 Dual 512d (5x5 d=2 4x4 CW 256d + Bit-LBP 3x3 4x4 256d)
    p48 = (y48 >> 1).astype(np.int32)
    resp_d2 = _edges_3x3(
        p48[0:44, 0:44], p48[0:44, 2:46], p48[0:44, 4:48],
        p48[2:46, 0:44], p48[2:46, 2:46], p48[2:46, 4:48],
        p48[4:48, 0:44], p48[4:48, 2:46], p48[4:48, 4:48],
    )
    edge_mag = np.abs(resp_d2).sum(axis=-1)
    if _OVAL44_MASK is not None:
        edge_mag = edge_mag * _OVAL44_MASK[:, :, 0]
    norm_d2 = _crelu_cell_norm(resp_d2, shift_r=1, grid=4, clip_max=127, cw_center=True)
    pool4 = norm_d2.reshape(4, 4, 16).astype(np.uint8)

    emb = None
    in_dim = _W_EMB_T.shape[0] if _W_EMB_T is not None else 0
    if _B_EMB is not None and _W_EMB_T is not None and in_dim in (256, 320, 512):
        if in_dim == 512:
            c = p48[2:46, 2:46]
            nbrs = (
                p48[1:45, 1:45], p48[1:45, 2:46], p48[1:45, 3:47], p48[2:46, 3:47],
                p48[3:47, 3:47], p48[3:47, 2:46], p48[3:47, 1:45], p48[2:46, 1:45],
            )
            ch_lbp = np.empty((44, 44, 16), dtype=np.int32)
            for k, nb in enumerate(nbrs):
                ge = (nb >= c)
                ch_lbp[:, :, 2 * k] = ge.astype(np.int32)
                ch_lbp[:, :, 2 * k + 1] = (~ge).astype(np.int32)
            if _OVAL44_MASK is not None:
                ch_lbp *= _OVAL44_MASK
            cells_lbp = ch_lbp.reshape(4, 11, 4, 11, 16).sum(axis=(1, 3)).reshape(16, 16).astype(np.int64)
            norm_lbp = np.empty_like(cells_lbp)
            for ci in range(16):
                cn = math.isqrt(int(np.dot(cells_lbp[ci], cells_lbp[ci]))) + 16
                norm_lbp[ci] = np.clip((cells_lbp[ci] * 64) // cn, 0, 127)
            v = np.concatenate([norm_d2.reshape(256), norm_lbp.reshape(256)])
        elif in_dim == 320:
            resp_d1 = _edges_3x3(
                p48[1:45, 1:45], p48[1:45, 2:46], p48[1:45, 3:47],
                p48[2:46, 1:45], p48[2:46, 2:46], p48[2:46, 3:47],
                p48[3:47, 1:45], p48[3:47, 2:46], p48[3:47, 3:47],
            )
            norm_d1 = _crelu_cell_norm(resp_d1, shift_r=3, grid=2, clip_max=127, cw_center=False)
            v = np.concatenate([norm_d2.reshape(256), norm_d1.reshape(64)])
        else:
            v = norm_d2.reshape(256)
        n = max(1, math.isqrt(int(np.dot(v, v))))
        proj = (v @ _W_EMB_T - ((_B_EMB * n) >> 8)) >> 4
        if _W2_EMB is not None and _B2_EMB is not None:
            h1 = np.maximum(0, proj)
            acc = proj * _W2_SKIP + (h1 @ _W2_EMB) + ((_B2_EMB * n) >> 8)
            proj = acc >> 7
        shift = 0
        max_abs = int(np.max(np.abs(proj)))
        while (max_abs >> shift) > 13000:
            shift += 1
        proj = proj >> shift
        norm = max(1, math.isqrt(int(np.dot(proj, proj))))
        emb = np.clip(np.trunc((proj * 120) / norm), -127, 127).astype(np.int8)

    return g24, p48.astype(np.uint8), edge_mag, pool4, emb


def read_fw_thresholds(main_c_path: Path | None = None):
    """Parse OPENSET_TH, HOLD_TH, MIN_GAP directly from firmware main.c (fallback 56, 48, 5)."""
    if main_c_path is None:
        main_c_path = REPO_ROOT / "firmware" / "face.X" / "main.c"
    open_th, hold_th, min_gap = 56, 48, 5
    if main_c_path.exists():
        txt = main_c_path.read_text()
        m1 = re.search(r"#define\s+OPENSET_TH\s+(\d+)", txt)
        m2 = re.search(r"#define\s+HOLD_TH\s+(\d+)", txt)
        m3 = re.search(r"#define\s+MIN_GAP\s+(\d+)", txt)
        if m1:
            open_th = int(m1.group(1))
        if m2:
            hold_th = int(m2.group(1))
        if m3:
            min_gap = int(m3.group(1))
    return open_th, hold_th, min_gap


def pic18_frame_variation(y48: np.ndarray) -> int:
    """Bit-exact mirror of main.c set_px() (shift >>1 before 2x2 avg) + frame_variation()."""
    p = (np.asarray(y48, dtype=np.uint8) >> 1).astype(np.uint16)
    g24 = (p.reshape(FRAME_N, 2, FRAME_N, 2).sum(axis=(1, 3)) >> 2).astype(np.int32)
    even_rows = g24[0:FRAME_N:2, :]
    return int(np.abs(np.diff(even_rows, axis=1)).sum())


def _pic18_normalize_vec(proj: np.ndarray) -> np.ndarray:
    p = np.asarray(proj, dtype=np.int64).copy()
    shift = 0
    max_abs = int(np.max(np.abs(p)))
    while (max_abs >> shift) > 13000:
        shift += 1
    p = p >> shift
    sq = int(np.dot(p, p))
    norm = max(1, math.isqrt(sq))
    return np.clip(np.trunc((p * 120) / norm), -127, 127).astype(np.int8)


class VirtualPIC18Port:
    """
    Bit-exact virtual PIC18F4520 UART device + EEPROM + ResMLP state machine.
    Matches firmware/face.X/main.c 100% down to every UART byte, frame_variation(),
    enroll_slot() blending/capping, predict_openset() hysteresis, and CMD_SCORES.
    """

    def __init__(self, max_slots=20, open_th=None, hold_th=None, min_gap=None):
        fw_open, fw_hold, fw_gap = read_fw_thresholds()
        self.max_slots = int(max_slots)
        self.open_th = fw_open if open_th is None else int(open_th)
        self.hold_th = fw_hold if hold_th is None else int(hold_th)
        self.min_gap = fw_gap if min_gap is None else int(min_gap)
        self.is_open = True
        self.baudrate = BAUD
        self.timeout = None
        self.slots = []
        self.hold_cls = -1
        self.hold_ttl = 0
        self.last_emb = np.zeros(24, dtype=np.int8)
        self.last_scores = {}
        self._rxbuf = bytearray()
        self._state = "IDLE"
        self._cmd = 0
        self._train_cls = 0
        self._frame_buf = bytearray()

    def reset_input_buffer(self):
        self._rxbuf.clear()

    def cancel_read(self):
        pass

    def close(self):
        self.is_open = False

    def reset_eeprom(self):
        self.slots.clear()
        self.hold_cls = -1
        self.hold_ttl = 0
        self.last_scores = {}

    def embed(self, y48: np.ndarray) -> np.ndarray:
        emb = pic18_pipeline_stages(np.asarray(y48, dtype=np.uint8))[4]
        if emb is None:
            return np.zeros(24, dtype=np.int8)
        return emb

    def enroll_frame(self, cls_id: int, y48: np.ndarray):
        """Mirror TRAIN48_V15 + enroll_slot() -> (var_ok, status_byte, detail_msg)."""
        emb = self.embed(y48)
        self.last_emb = emb
        if pic18_frame_variation(y48) < 120:
            return False, 254, "flat/low-var"
        if cls_id > 9:
            return True, 0, "invalid class"
        if not np.any(emb):
            self.hold_cls, self.hold_ttl = -1, 0
            return True, 254, "empty"

        cnt = len(self.slots)
        target = cnt
        matches = 0
        best = -(1 << 31) + 1
        emb32 = emb.astype(np.int32)
        for i, (c, s_emb) in enumerate(self.slots):
            if c != cls_id:
                continue
            matches += 1
            score = int(np.dot(emb32, s_emb.astype(np.int32)))
            if score > best:
                best = score
                target = i

        per_cls_cap = 4 if self.max_slots > 10 else 2
        if matches < per_cls_cap and best < 82 * 144 and cnt < self.max_slots:
            target = cnt
        if target == self.max_slots:
            self.hold_cls, self.hold_ttl = -1, 0
            return True, 0, "EEPROM full"

        merged = False
        if target < cnt:
            if best < 0:
                self.hold_cls, self.hold_ttl = -1, 0
                return True, 254, "negative dot"
            new_emb = _pic18_normalize_vec(emb32 + self.slots[target][1].astype(np.int32))
            self.slots[target] = (int(cls_id), new_emb)
            merged = True
        else:
            self.slots.append((int(cls_id), emb.copy()))
            matches += 1

        self.hold_cls, self.hold_ttl = -1, 0
        status = ((matches << 5) | (self.max_slots - len(self.slots))) & 0xFF
        msg = f"merged slot {target + 1}" if merged else f"slot {len(self.slots)}/{self.max_slots}"
        return True, status, msg

    def predict_frame(self, y48: np.ndarray):
        """Mirror PREDICT48_V15 + predict_openset() -> (var_ok, pred_ch, sim_pct, gap_pct)."""
        emb = self.embed(y48)
        self.last_emb = emb
        if pic18_frame_variation(y48) < 120:
            if self.hold_ttl > 0:
                self.hold_ttl -= 1
            if self.hold_ttl == 0:
                self.hold_cls = -1
            self.last_scores = {}
            return False, "?", 0, 0

        if not self.slots:
            self.last_scores = {}
            self.hold_cls, self.hold_ttl = -1, 0
            return True, "?", 0, 0

        emb32 = emb.astype(np.int32)
        best_dot, second_dot, best_cls = 0, 0, 0
        scores = {}
        for c, slot_emb in self.slots:
            dot = int(np.dot(emb32, slot_emb.astype(np.int32)))
            pct_c = min(100, dot // 144) if dot > 0 else 0
            if c not in scores or pct_c > scores[c]:
                scores[c] = pct_c
            if dot > best_dot:
                if c != best_cls:
                    second_dot = best_dot
                best_dot = dot
                best_cls = c
            elif c != best_cls and dot > second_dot:
                second_dot = dot
        self.last_scores = dict(sorted(scores.items()))

        pct = min(100, best_dot // 144) if best_dot > 0 else 0
        gap = best_dot - second_dot
        gap_pct = max(0, gap // 144)
        if pct >= self.open_th and gap >= self.min_gap * 144:
            self.hold_cls = best_cls
            self.hold_ttl = 2
            return True, str(best_cls), pct, gap_pct
        if self.hold_ttl > 0 and best_cls == self.hold_cls and pct >= self.hold_th and gap >= 3 * 144:
            self.hold_ttl -= 1
            return True, str(self.hold_cls), pct, gap_pct
        self.hold_cls = -1
        self.hold_ttl = 0
        return True, "?", pct, gap_pct

    def scores_packet(self) -> bytes:
        sc = [255] * 10
        emb32 = self.last_emb.astype(np.int32)
        for c, slot_emb in self.slots:
            if 0 <= c < 10:
                dot = int(np.dot(emb32, slot_emb.astype(np.int32)))
                pct = min(100, dot // 144) if dot > 0 else 0
                if sc[c] == 255 or pct > sc[c]:
                    sc[c] = pct
        return bytes(sc)

    def write(self, data: bytes):
        for b in data:
            if self._state == "IDLE":
                if b == CMD_PING:
                    self._rxbuf.extend(b"P")
                elif b == 0xA5:  # CMD_PROFILE
                    self._rxbuf.extend(struct.pack("<2B4IBBi", ord("V"), 22, 0, 0, 0, 0, self.max_slots, 1, 0))
                elif b == CMD_RESET:
                    self.reset_eeprom()
                    self._rxbuf.extend(b"K")
                elif b == CMD_SCORES:
                    self._rxbuf.extend(self.scores_packet())
                elif b == TRAIN48_V12:
                    self._cmd = b
                    self._state = "WAIT_CLS"
                elif b == PREDICT48_V12:
                    self._cmd = b
                    self._frame_buf.clear()
                    self._state = "RX_ROWS"
                    self._rxbuf.extend(b"R")
            elif self._state == "WAIT_CLS":
                self._train_cls = b
                self._frame_buf.clear()
                self._state = "RX_ROWS"
                self._rxbuf.extend(b"R")
            elif self._state == "RX_ROWS":
                self._frame_buf.append(b)
                n_bytes = len(self._frame_buf)
                if n_bytes % SENSOR_N == 0:
                    row = n_bytes // SENSOR_N - 1
                    if row < SENSOR_N - 1:
                        self._rxbuf.extend(b"R")
                    else:
                        self._rxbuf.extend(b"A")
                        y48 = np.frombuffer(bytes(self._frame_buf), dtype=np.uint8).reshape(SENSOR_N, SENSOR_N)
                        if self._cmd == TRAIN48_V12:
                            ok, cls_cnt, _ = self.enroll_frame(self._train_cls, y48)
                            self._rxbuf.extend(bytes([0, 0, 24 if ok else 0, cls_cnt]))
                        else:
                            ok, pred_ch, sim_pct, _ = self.predict_frame(y48)
                            self._rxbuf.extend(bytes([0, 0, 24 if ok else 0, ord(pred_ch), sim_pct]))
                        self._state = "IDLE"
        return len(data)

    def read(self, n: int) -> bytes:
        out = bytes(self._rxbuf[:n])
        del self._rxbuf[:n]
        return out

def render_pool_grid(pool):
    # 16 channels arranged in 4x4 tiles, each GxG with 1-px dark grid lines
    g = pool.shape[0]
    vmax = max(1, int(pool.max()))
    scaled = np.clip(pool.astype(np.int32) * 255 // vmax, 0, 255).astype(np.uint8)
    step = g + 1
    grid = np.full((4 * step - 1, 4 * step - 1), 36, dtype=np.uint8)
    for ch in range(16):
        r, c = divmod(ch, 4)
        grid[r * step:r * step + g, c * step:c * step + g] = scaled[:, :, ch]
    return grid

def render_emb_bars(emb, width=120, height=84):
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    mid = height // 2
    canvas[mid, :, :] = (75, 75, 75)
    if emb is None:
        return canvas
    bar_w = width // 24
    for d, val in enumerate(emb):
        x0 = d * bar_w + 1
        x1 = max(x0 + 1, (d + 1) * bar_w - 1)
        h = int(abs(int(val)) * (mid - 4) // 127)
        if val >= 0:
            canvas[mid - h:mid, x0:x1] = (72, 214, 156)
        else:
            canvas[mid + 1:mid + 1 + h, x0:x1] = (238, 120, 82)
    return canvas

def render_oled_face(g24_7bit):
    # 與 oled.h oled_draw_face() 完全一致：自適應對比 + 2x2 Bayer 抖動 48x48
    vmin = int(g24_7bit.min())
    vmax = int(g24_7bit.max())
    span = (vmax - vmin) if (vmax > vmin + 8) else 8
    t0 = vmin + (span * 1) // 5
    t1 = vmin + (span * 2) // 5
    t2 = vmin + (span * 3) // 5
    t3 = vmin + (span * 4) // 5
    out = np.zeros((48, 48), dtype=np.uint8)
    out[0::2, 0::2] = np.where(g24_7bit > t0, 255, 0)
    out[0::2, 1::2] = np.where(g24_7bit > t2, 255, 0)
    out[1::2, 0::2] = np.where(g24_7bit > t3, 255, 0)
    out[1::2, 1::2] = np.where(g24_7bit > t1, 255, 0)
    return out

def query_version_info(ser):
    ser.write(b'\xa5')
    packet = ser.read(24)
    if len(packet) == 24 and packet[0:1] == b'V':
        return packet[1], (packet[18] if packet[1] >= 13 and packet[18] in (10, 20) else 10)
    return 0, 10

def query_version(ser):
    return query_version_info(ser)[0]

def supports_fast(ser):
    return query_version(ser) >= 10

class PIC18FaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PIC18F4520 即時人臉辨識")
        self.ser = None
        # One serial transaction at a time. Video frames never enter a FIFO.
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.pending = None
        self.epoch = 0
        self.latest = None
        self.completed = deque(maxlen=12)
        self.live = tk.BooleanVar(value=True)
        self.result = tk.StringVar(value="等待辨識")
        self.metrics = tk.StringVar()
        self.scores_var = tk.StringVar(value="")
        self.last_scores_text = ""
        self.closing = False

        self.cam_idx = 0
        self.cap = None
        self.use_imported = False
        self.imported_bgr = None
        self.img_zoom = tk.DoubleVar(value=1.0)
        self.img_mirror = tk.BooleanVar(value=False)
        self.img_dx = 0.0
        self.img_dy = 0.0
        self._cam_view = (1.0, 0.0, 0.0)
        self._img_view = (1.0, 0.0, 0.0)
        self._last_src_shape = None
        self._drag_xy = None
        self.last_roi_bgr = None
        self.last_sensor_y = None
        self.last_box = None
        self.last_conf = 0
        self._prev_loc_box = None
        self.active_roi = tk.BooleanVar(value=False)
        self.sensor_win = None  # (cx, cy, side) for v14/v15 smooth tracking
        self.no_face_streak = 0
        self.cls_var = tk.IntVar(value=0)
        self.fw_ver = 0
        self.max_slots = 10


        self._build_ui()
        self._open_camera(self.cam_idx)
        self.on_ping()
        self._poll()
        self._update_loop()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(top, width=DISPLAY_N, height=DISPLAY_N, bg="#111")
        self.canvas.grid(row=0, column=0, rowspan=7, padx=(0, 12), pady=4)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.canvas.bind("<MouseWheel>", self._on_wheel)

        panel=ttk.Frame(top)
        panel.grid(row=8,column=0,columnspan=2,sticky="ew",pady=(6,2))
        ttk.Checkbutton(panel,text="即時辨識",variable=self.live,command=self._toggle).pack(side=tk.LEFT)
        ttk.Label(panel,textvariable=self.result,font=("Helvetica",18,"bold")).pack(side=tk.LEFT,padx=18)
        ttk.Label(panel,textvariable=self.metrics).pack(side=tk.RIGHT)

        self.status_var = tk.StringVar(value="初始化中...")
        ttk.Label(top, textvariable=self.status_var, width=48, anchor="w",
                  font=("Helvetica", 12, "bold")).grid(row=9, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Label(top, textvariable=self.scores_var, width=48, anchor="w",
                  font=("Helvetica", 11), foreground="#1565C0").grid(row=10, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        row0 = ttk.Frame(top)
        row0.grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Button(row0, text="連線/Ping", command=self.on_ping).pack(side=tk.LEFT, padx=2)
        ttk.Button(row0, text="切換鏡頭", command=self.on_switch_cam).pack(side=tk.LEFT, padx=2)
        ttk.Button(row0, text="匯入參考圖", command=self.on_import_img).pack(side=tk.LEFT, padx=2)
        ttk.Button(row0, text="回即時鏡頭", command=self.on_live_cam).pack(side=tk.LEFT, padx=2)

        zframe = ttk.LabelFrame(top, text="OV7670 感測器模擬（無 PC 抗鋸齒）", padding=6)
        zframe.grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(zframe, text=f"鏡頭定焦 {FIXED_ZOOM:.1f}x · 48×48 最近鄰跳點 · 僅取 Y 通道").pack(anchor="w")

        img_bar = ttk.Frame(zframe)
        img_bar.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(img_bar, text="畫面縮放").pack(side=tk.LEFT)
        self.img_zoom_scale = ttk.Scale(
            img_bar, from_=0.5, to=4.0, variable=self.img_zoom,
            command=self._on_img_zoom_change
        )
        self.img_zoom_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.img_zoom_lbl = ttk.Label(img_bar, text="1.00x", width=5)
        self.img_zoom_lbl.pack(side=tk.LEFT)
        self.img_reset_btn = ttk.Button(img_bar, text="重設", width=4, command=self._reset_imported_view)
        self.img_reset_btn.pack(side=tk.LEFT, padx=(4, 0))
        self.img_mirror_chk = ttk.Checkbutton(img_bar, text="鏡像", variable=self.img_mirror)
        self.img_mirror_chk.pack(side=tk.LEFT, padx=(6, 0))
        self.img_hint_lbl = ttk.Label(zframe, text="滾輪縮放、拖曳畫布將臉對準遮罩", foreground="#666")
        self.img_hint_lbl.pack(anchor="w", pady=(2, 0))
        self._sync_img_controls()

        self.fast=False
        self.full=tk.BooleanVar(value=False)
        self.remove_bg=tk.BooleanVar(value=False)
        opt_row = ttk.Frame(top)
        opt_row.grid(row=2, column=1, sticky="ew")
        ttk.Checkbutton(opt_row, text="改用 PIC18 Haar 自動定位", variable=self.active_roi, command=self._reset_sensor_win).pack(side=tk.LEFT)
        ttk.Checkbutton(opt_row, text="去背＋白底", variable=self.remove_bg, command=self._invalidate).pack(side=tk.LEFT, padx=(10, 0))
        ttk.Checkbutton(opt_row, text="五位置", variable=self.full, command=self._invalidate).pack(side=tk.LEFT, padx=(10, 0))

        tframe = ttk.LabelFrame(top, text="1. 晶片端註冊（存入 EEPROM，斷電保留）", padding=6)
        tframe.grid(row=3, column=1, sticky="ew", pady=4)
        for c in range(5):
            ttk.Radiobutton(tframe, text=f"人 {c}", value=c,
                            variable=self.cls_var).pack(side=tk.LEFT, padx=4)
        train_row = ttk.Frame(top)
        train_row.grid(row=4, column=1, sticky="ew", pady=4)
        ttk.Button(train_row, text="註冊目前畫面 (TRAIN)", command=self.on_train).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(train_row, text="1-Shot 強化註冊 (4視角→EEPROM)", command=self.on_train_4shot).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        ttk.Button(top, text="2. 單次辨識（暫停即時模式）", command=self.on_predict).grid(
            row=5, column=1, sticky="ew", pady=4)

        ttk.Button(top, text="清除 EEPROM 全部模板 (RESET)", command=self.on_reset).grid(
            row=6, column=1, sticky="ew", pady=4)

        pframe = ttk.LabelFrame(top, text="實際傳給 PIC18 的影像與各階段運算（每次通訊同步更新）", padding=6)
        pframe.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        self.stage_lbls = {}
        self._tk_stages = {}
        stage_specs = [
            ("p14",  "1. 實傳 48×48 (綠框)"),
            ("g24",  "2. 定位 24×24"),
            ("edge", "3. 5×5空洞邊緣"),
            ("pool", "4. 4×4×16 Cell"),
            ("emb",  "5. 24維 Embedding"),
            ("oled", "6. OLED 48×48"),
        ]
        for key, title in stage_specs:
            box = ttk.Frame(pframe)
            box.pack(side=tk.LEFT, expand=True, padx=4)
            ttk.Label(box, text=title, font=("Helvetica", 10)).pack()
            lbl = ttk.Label(box)
            lbl.pack(pady=(2, 0))
            self.stage_lbls[key] = lbl

    def _open_camera(self, idx):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(idx)
        self.cam_idx = idx

    def _connect_serial(self):
        try:
            if SIM_MODE:
                if not isinstance(self.ser, VirtualPIC18Port):
                    self.ser = VirtualPIC18Port(max_slots=SIM_SLOTS)
                self.ser.reset_input_buffer()
                self.ser.write(bytes([CMD_PING]))
                if self.ser.read(1) != b"P":
                    raise RuntimeError("本機模擬初始化失敗")
                self.fw_ver, self.max_slots = query_version_info(self.ser)
                self.fast = True
                self.legacy = False
                ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                if hasattr(self, "root"):
                    self.root.after(0, lambda: (self.active_roi.set(False), self._sync_img_controls()))
                return f"本機模擬 PIC18 (v{self.fw_ver} 雙層ResMLP 512d+LBP · {ee_tag})"
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.ser = serial.Serial(PORT, BAUD, timeout=0.65,write_timeout=2)
            for baud in (BAUD, BAUD_V10, 9600):
                self.ser.baudrate = baud
                time.sleep(0.15)
                self.ser.reset_input_buffer()
                self.ser.write(bytes([CMD_PING]))
                if self.ser.read(1) == b"P":
                    if baud >= BAUD_V10:
                        self.fw_ver, self.max_slots = query_version_info(self.ser)
                    else:
                        self.fw_ver, self.max_slots = 0, 10
                    self.fast = self.fw_ver >= 10
                    self.ser.timeout = None  # 不設讀取逾時，完整等待 PIC18 運算回傳
                    self.legacy = baud == 9600
                    if self.fw_ver >= 22:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v22 雙層ResMLP 512d+LBP ({ee_tag})"
                        if hasattr(self, "root"):
                            self.root.after(0, lambda: (self.active_roi.set(False), self._sync_img_controls()))
                    elif self.fw_ver == 21:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v21 雙分支512d+LBP ({ee_tag})"
                        if hasattr(self, "root"):
                            self.root.after(0, lambda: (self.active_roi.set(False), self._sync_img_controls()))
                    elif self.fw_ver == 20:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v20 雙尺度320d 48×48 ({ee_tag})"
                    elif self.fw_ver == 19:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v19 GFNet 掃視24→聚焦48 ({ee_tag})"
                    elif self.fw_ver == 18:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v18 正/側臉群聚 Haar + 48×48 ({ee_tag})"
                    elif self.fw_ver == 17:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v17 OpenCV Haar 定位 + 48×48 ({ee_tag})"
                    elif self.fw_ver == 16:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v16 信心觸發兩階段 48×48 + PICO ({ee_tag})"
                    elif self.fw_ver == 15:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v15 兩階段 48×48 + PICO ({ee_tag})"
                    elif self.fw_ver == 14:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v14 PICO定位 + OLED ({ee_tag})"
                    elif self.fw_ver == 13:
                        ee_tag = "AT24C02 20格" if self.max_slots >= 20 else "內建 10格"
                        version = f"v13 多尺度 + OLED ({ee_tag})"
                    elif self.fw_ver == 12:
                        version = "v12 48×48 6×6 RootSIFT + OLED"
                    elif self.fw_ver == 11:
                        version = "v11 OV7670 48×48 + OLED"
                    elif self.fw_ver == 10:
                        version = "v10 14×14 相容"
                    else:
                        version = "舊版 24×24"
                    msg = f"已連線 {PORT} ({version} {baud} baud)"
                    return msg
            raise RuntimeError("115200 / 38400 / 9600 PING 無回應")
        except Exception as e:
            if self.ser:
                self.ser.close()
            self.ser = None
            raise RuntimeError(f"串口連線失敗 {e}") from e

    def _make_sensor_y48(self, roi_bgr):
        sub = cv2.resize(roi_bgr, (SENSOR_N, SENSOR_N), interpolation=cv2.INTER_NEAREST)
        return cv2.cvtColor(sub, cv2.COLOR_BGR2YUV)[:, :, 0]

    def _make_sensor_g24(self, roi_bgr):
        # OV7670 48x48 nearest -> 2x2 average to 24x24 (eliminates single-pixel twinkling in Haar)
        y48 = self._make_sensor_y48(roi_bgr)
        return y48.reshape(FRAME_N, 2, FRAME_N, 2).mean(axis=(1, 3)).astype(np.uint8)

    def _crop_box_to_y48(self, roi_bgr, bx, by, bsz, pad=BOX_PAD):
        """Crop PIC18's requested green box (0..24) directly from roi_bgr and sample 48x48 Y."""
        h, w = roi_bgr.shape[:2]
        cx = (bx + bsz / 2.0) / float(FRAME_N) * w
        cy = (by + bsz / 2.0) / float(FRAME_N) * h
        side = (bsz / float(FRAME_N)) * min(h, w) * (1.0 + 2.0 * pad)
        side = max(float(SENSOR_N), min(float(min(h, w)), side))
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))
        s_int = max(SENSOR_N, int(round(side)))
        x0 = max(0, min(w - s_int, x0))
        y0 = max(0, min(h - s_int, y0))
        crop = roi_bgr[y0:y0 + s_int, x0:x0 + s_int]
        return self._make_sensor_y48(crop)

    def _locate_24(self, roi_bgr):
        """Stage 1: send 24x24 (576B, zero sleep @ 115200) -> (bx, by, bsz, conf, g24_u8)."""
        g24 = self._make_sensor_g24(roi_bgr)
        self.ser.reset_input_buffer()
        self.ser.write(bytes([CMD_LOCATE]))
        self.ser.write(g24.tobytes())
        if self.ser.read(1) != b"A":
            raise RuntimeError("Stage-1 定位未收到 ACK")
        loc = self.ser.read(4)
        if len(loc) != 4:
            raise RuntimeError("Stage-1 定位回傳超時")
        return loc[0], loc[1], loc[2], loc[3], g24

    def _glance_24(self, y48):
        """Stage 2A (v19 GFNet): send green-box 24x24 (576B) -> (early, ch, pct, g24_u8)."""
        g24 = self._downsample_48_to_24(y48)
        self.ser.reset_input_buffer()
        self.ser.write(bytes([CMD_GLANCE]))
        self.ser.write(g24.tobytes())
        if self.ser.read(1) != b"A":
            raise RuntimeError("Glance 24×24 未收到 ACK")
        res = self.ser.read(3)
        if len(res) != 3 or res[1] not in b"0123456789?" or res[2] > 100:
            raise RuntimeError(f"Glance 回傳異常: {res!r}")
        return res[0], chr(res[1]), res[2], g24

    def _downsample_48_to_24(self, y48):
        return y48.reshape(FRAME_N, 2, FRAME_N, 2).mean(axis=(1, 3)).astype(np.uint8)

    def _reset_sensor_win(self):
        self.sensor_win = None
        self.no_face_streak = 0
        self._sync_img_controls()
        self._invalidate()

    def _crop_active_window(self, frame_bgr):
        f = cv2.flip(frame_bgr, 1)
        h, w = f.shape[:2]
        base = float(min(h, w))
        if self.sensor_win is None:
            self.sensor_win = [w / 2.0, h / 2.0, base]
        cx, cy, side = self.sensor_win
        side = max(base / 3.2, min(base, side))
        half = side / 2.0
        cx = max(half, min(w - half, cx))
        cy = max(half, min(h - half, cy))
        self.sensor_win = [cx, cy, side]
        x0 = max(0, int(round(cx - half)))
        y0 = max(0, int(round(cy - half)))
        s_int = max(SENSOR_N, int(round(side)))
        x1 = min(w, x0 + s_int)
        y1 = min(h, y0 + s_int)
        return f[y0:y1, x0:x1]

    def _apply_pic18_window_request(self, bx, by, bsz):
        """Update OV7670 simulated sensor window strictly from PIC18's returned PICO box (0..24)."""
        if not hasattr(self, "active_roi") or self.use_imported or not self.active_roi.get() or self.sensor_win is None:
            return
        if bsz <= 0:
            self.no_face_streak += 1
            if self.no_face_streak >= 4:
                self.sensor_win = None  # Zoom back out to 1.0x wide FOV to re-acquire face
            return
        self.no_face_streak = 0
        cx, cy, side = self.sensor_win
        x0, y0 = cx - side / 2.0, cy - side / 2.0
        # Target center & size requested by PIC18 so face fills ~76% of the 24x24 sensor window
        tcx = x0 + ((bx + bsz / 2.0) / float(FRAME_N)) * side
        tcy = y0 + ((by + bsz / 2.0) / float(FRAME_N)) * side
        tside = (bsz / float(FRAME_N)) * side / 0.76
        # Deadzone to prevent micro-jitter when already well-centered
        if abs(tcx - cx) < side * 0.04 and abs(tcy - cy) < side * 0.04 and abs(tside - side) < side * 0.08:
            return
        # Smooth servo update (clamped to max 3.2x zoom in _crop_active_window / here)
        min_side = max(float(SENSOR_N), side * 0.55)
        tside = max(min_side, tside)
        self.sensor_win = [
            0.65 * cx + 0.35 * tcx,
            0.65 * cy + 0.35 * tcy,
            0.70 * side + 0.30 * tside,
        ]

    def _render_stages(self, y48, box=None, loc_g24=None):
        if not hasattr(self, "stage_lbls") or self.closing:
            return
        g24, p48, edge_mag, pool, emb = pic18_pipeline_stages(y48)
        emax = max(1, int(edge_mag.max()))
        edge_u8 = np.clip(edge_mag * 255 // emax, 0, 255).astype(np.uint8)
        g24_disp = loc_g24 if loc_g24 is not None else (g24 << 1)
        g24_rgb = cv2.cvtColor(cv2.resize(g24_disp, (84, 84), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
        if box is not None and box[2] > 0:
            sc = 84.0 / float(FRAME_N)
            x0, y0 = int(round(box[0] * sc)), int(round(box[1] * sc))
            x1, y1 = int(round((box[0] + box[2]) * sc)), int(round((box[1] + box[2]) * sc))
            cv2.rectangle(g24_rgb, (x0, y0), (x1, y1), (72, 214, 156), 1)
        stage_imgs = {
            "p14":  cv2.resize((p48 << 1), (84, 84), interpolation=cv2.INTER_NEAREST),
            "g24":  g24_rgb,
            "edge": cv2.resize(edge_u8, (84, 84), interpolation=cv2.INTER_NEAREST),
            "pool": cv2.resize(render_pool_grid(pool), (84, 84), interpolation=cv2.INTER_NEAREST),
            "emb":  render_emb_bars(emb, width=120, height=84),
            "oled": cv2.resize(render_oled_face(g24), (84, 84), interpolation=cv2.INTER_NEAREST),
        }
        for k, arr in stage_imgs.items():
            tk_im = ImageTk.PhotoImage(Image.fromarray(arr))
            self._tk_stages[k] = tk_im
            self.stage_lbls[k].configure(image=tk_im)

    def _update_loop(self):
        frame = None
        mirror = False
        if self.use_imported and self.imported_bgr is not None:
            frame = self.imported_bgr.copy()
        elif self.cap is not None and self.cap.isOpened():
            ret, f = self.cap.read()
            if ret and f is not None:
                frame = f
                mirror = True

        if frame is not None:
            manual_guide = False
            if not self.active_roi.get():
                manual_guide = True
                do_mirror = self.img_mirror.get() if self.use_imported else mirror
                src = cv2.flip(frame, 1) if do_mirror else frame
                self._last_src_shape = src.shape[:2]
                sq = crop_imported_view(src, self.img_zoom.get(), self.img_dx, self.img_dy)
                disp = cv2.resize(sq, (DISPLAY_N, DISPLAY_N), interpolation=cv2.INTER_LINEAR)
                disp = apply_face_guide_overlay(disp, GUIDE_BOX_FRAC)
                roi, _ = crop_guide_box(sq, GUIDE_BOX_FRAC)
            elif self.use_imported:
                src = cv2.flip(frame, 1) if self.img_mirror.get() else frame
                self._last_src_shape = src.shape[:2]
                roi = crop_imported_view(src, self.img_zoom.get(), self.img_dx, self.img_dy)
            elif self.active_roi.get() and self.fw_ver >= 16:
                # v16: keep steady wide 1.0x square FOV on canvas; PIC18 Stage-1 box crops directly for Stage 2
                f = cv2.flip(frame, 1)
                h, w = f.shape[:2]
                side = min(h, w)
                x0, y0 = (w - side) // 2, (h - side) // 2
                roi = f[y0:y0 + side, x0:x0 + side]
            else:
                roi = self._crop_active_window(frame)
            if self.remove_bg.get():
                roi = remove_bg_white(roi)
            self.last_roi_bgr = roi
            if not manual_guide:
                disp = cv2.resize(roi, (DISPLAY_N, DISPLAY_N), interpolation=cv2.INTER_LINEAR)

            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            self._tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_img)
            if manual_guide:
                self.canvas.create_text(
                    DISPLAY_N // 2, 16, anchor=tk.CENTER,
                    text="請將臉對準遮罩（眼睛對準橫線）",
                    fill="#d8f5e5", font=("Helvetica", 12, "bold"),
                )
            elif self.last_box is not None and self.last_box[2] > 0:
                bx, by, bsz = self.last_box
                sc = DISPLAY_N / float(FRAME_N)
                locked = (self.fw_ver < 16) or (self.last_conf >= PICO_CONF_TH)
                color = "#48d69c" if locked else "#f0c040"
                self.canvas.create_rectangle(
                    bx * sc, by * sc, (bx + bsz) * sc, (by + bsz) * sc,
                    outline=color, width=2
                )
                if self.fw_ver >= 16 and self.last_conf > 0:
                    tag = f"鎖定 {self.last_conf}%" if locked else f"定位中 {self.last_conf}%"
                    self.canvas.create_text(
                        bx * sc + 4, max(12, by * sc - 10), anchor=tk.W,
                        text=tag, fill=color, font=("Helvetica", 11, "bold")
                    )
            y48 = self._make_sensor_y48(roi)
            self.last_sensor_y = y48
            self.latest = (roi.copy(), y48) if (self.fw_ver >= 16 and self.active_roi.get()) else y48
            self._dispatch()
        elif self.last_roi_bgr is not None:
            self._invalidate()
            self.result.set("沒有鏡頭畫面")
            self.canvas.delete("all")
            for lbl in self.stage_lbls.values():
                lbl.configure(image="")

        self.root.after(40, self._update_loop)

    def _send_frame_chunked(self, y48, mode):
        if mode == "48v12":
            init_r = self.ser.read(1)
            if not init_r:
                raise RuntimeError("串口已中斷，請按連線/Ping 重試")
            if init_r != b"R":
                raise RuntimeError("PIC 未就緒（未收到初始 'R'）")
            raw = y48.astype(np.uint8)
            for y in range(SENSOR_N):
                self.ser.write(raw[y].tobytes())
                ack = self.ser.read(1)
                if not ack:
                    raise RuntimeError("串口已中斷，請按連線/Ping 重試")
                expected = b"A" if y == SENSOR_N - 1 else b"R"
                if ack != expected:
                    raise RuntimeError(f"第 {y} 列同步失敗，收到: {ack!r}")
            return
        if mode == "48":
            self.ser.write(y48.astype(np.uint8).tobytes())
            if self.ser.read(1) != b"A":
                raise RuntimeError("未收到 48×48 ACK")
            return
        g24 = self._downsample_48_to_24(y48) if y48.shape == (SENSOR_N, SENSOR_N) else y48
        if mode == "14":
            self.ser.write(crop14(g24).tobytes())
            if self.ser.read(1)!=b"A":
                raise RuntimeError("未收到 14×14 ACK")
            return
        data = g24.astype(np.uint8).tobytes()
        if not self.legacy:
            self.ser.write(data)
        else:
            for i in range(0, len(data), 32):
                self.ser.write(data[i:i + 32])
                self.ser.flush()
                time.sleep(0.005)
        ack = self.ser.read(1)
        if ack != b"A":
            raise RuntimeError(f"未收到 ACK ('A')，實際收到: {ack!r}")

    def _invalidate(self):
        self.epoch+=1
        self.latest=None
        self.last_roi_bgr=None
        self.last_sensor_y=None
        self.last_box=None
        self.last_conf=0
        self._prev_loc_box=None
        self.completed.clear()
        self.metrics.set("")
        self.result.set("等待辨識" if self.live.get() and not self.use_imported else "已暫停")

    def _toggle(self):
        self._invalidate()
        if self.use_imported:
            self.result.set("圖片模式")
        elif self.live.get() and self.ser is None:
            self.on_ping()

    def _start(self,kind,fn):
        self.job=(kind,self.epoch,self.executor.submit(fn))

    def _manual(self,kind,fn):
        if self.pending or (self.job and self.job[0]!="live"):
            self.status_var.set("上一個操作尚未完成")
            return
        self._invalidate()
        self.status_var.set(kind+"中…")
        if self.job:
            self.pending=(kind,fn)
        else:
            self._start(kind,fn)

    def _dispatch(self):
        if (self.closing or self.job or self.pending or self.latest is None
                or self.use_imported or not self.live.get() or self.ser is None):
            return
        frame, self.latest = self.latest, None
        full = self.full.get()
        self._start("live", lambda: self._predict(frame, full))

    def _poll(self):
        if self.closing:
            return
        if self.job and self.job[2].done():
            kind,epoch,future=self.job
            self.job=None
            try:
                value=future.result()
                if kind in ("live","單次辨識"):
                    if epoch==self.epoch:
                        name,score,ms=value
                        if score is not None:
                            self.result.set(f"{name}  ·  {score} 分")
                        elif kind != "live":
                            self.result.set(name)
                        rate=""
                        if kind=="live":
                            now=time.perf_counter()
                            self.completed.append(now)
                            if len(self.completed)>1:
                                fps=(len(self.completed)-1)/(now-self.completed[0])
                                rate=f"  ·  {fps:.1f} 次／秒"
                        else:
                            self.status_var.set("單次辨識完成")
                        self.metrics.set(f"{ms:.0f} ms"+rate)
                        if hasattr(self, "scores_var"):
                            self.scores_var.set(getattr(self, "last_scores_text", ""))
                else:
                    self.status_var.set(value)
                    if kind == "清除" and hasattr(self, "scores_var"):
                        self.last_scores_text = ""
                        self.scores_var.set("")
            except Exception as exc:
                if not (self.pending and self.pending[0] == "連線"):
                    self.pending = None
                self.live.set(False)
                self._invalidate()
                self.status_var.set(f"已暫停，請重新連線。{exc}")
            if self.pending:
                request,self.pending=self.pending,None
                self._start(*request)
            else:
                self._dispatch()
        self.root.after(10,self._poll)

    def on_ping(self):
        self.live.set(False)
        self._invalidate()
        self.status_var.set("重新連線中…")
        if self.job:
            if self.ser is not None:
                try:
                    self.ser.cancel_read()
                except Exception:
                    pass
            self.pending = ("連線", self._connect_serial)
        else:
            self.pending = None
            self._start("連線", self._connect_serial)

    def _can_adjust_view(self):
        return bool(self.use_imported or not self.active_roi.get())

    def _sync_img_controls(self):
        if not hasattr(self, "img_zoom_scale"):
            return
        can_zoom = self._can_adjust_view()
        state = "normal" if can_zoom else "disabled"
        self.img_zoom_scale.configure(state=state)
        self.img_reset_btn.configure(state=state)
        self.img_mirror_chk.configure(state="normal" if self.use_imported else "disabled")
        self.canvas.configure(cursor="fleur" if can_zoom else "")

    def _on_img_zoom_change(self, _val=None):
        self.img_zoom_lbl.configure(text=f"{self.img_zoom.get():.2f}x")

    def _reset_imported_view(self):
        self.img_zoom.set(1.0)
        self.img_dx = 0.0
        self.img_dy = 0.0
        self._on_img_zoom_change()

    def _on_drag_start(self, event):
        if self._can_adjust_view():
            self._drag_xy = (event.x, event.y)

    def _on_drag_move(self, event):
        if not self._can_adjust_view() or self._drag_xy is None:
            return
        dx_px = event.x - self._drag_xy[0]
        dy_px = event.y - self._drag_xy[1]
        self._drag_xy = (event.x, event.y)
        src_shape = self._last_src_shape or (self.imported_bgr.shape[:2] if self.imported_bgr is not None else (DISPLAY_N, DISPLAY_N))
        h, w = src_shape
        side = max(SENSOR_N, int(round(min(h, w) / max(0.5, float(self.img_zoom.get())))))
        scale = side / float(DISPLAY_N)
        self.img_dx += dx_px * scale
        self.img_dy += dy_px * scale

    def _on_drag_end(self, _event):
        self._drag_xy = None

    def _on_wheel(self, event):
        if not self._can_adjust_view():
            return
        step = 0.1 if event.delta > 0 else -0.1
        z = min(4.0, max(0.5, self.img_zoom.get() + step))
        self.img_zoom.set(round(z, 2))
        self._on_img_zoom_change()

    def on_switch_cam(self):
        self.on_live_cam()
        self._open_camera((self.cam_idx + 1) % 3)
        self.status_var.set(f"已切換至鏡頭 #{self.cam_idx}")

    def on_import_img(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("錯誤", "無法讀取圖片")
            return
        if not self.use_imported and hasattr(self, "img_zoom"):
            self._cam_view = (float(self.img_zoom.get()), self.img_dx, self.img_dy)
        self.imported_bgr = img
        self.use_imported = True
        self._reset_imported_view()
        self._sync_img_controls()
        self._invalidate()
        self.result.set("圖片模式")
        self.status_var.set(f"已匯入參考圖: {path.split('/')[-1]}（拖曳調整位置、滾輪縮放對準遮罩）")

    def on_live_cam(self):
        if hasattr(self, "img_zoom"):
            if self.use_imported:
                self._img_view = (float(self.img_zoom.get()), self.img_dx, self.img_dy)
            z, dx, dy = getattr(self, "_cam_view", (1.0, 0.0, 0.0))
            self.img_zoom.set(z)
            self.img_dx, self.img_dy = dx, dy
            self._on_img_zoom_change()
        self.use_imported = False
        self._sync_img_controls()
        self._invalidate()
        self.status_var.set("已切回即時鏡頭")

    def _pic18_auto_frame_imported(self):
        """Ask PIC18 (CMD_LOCATE) where the face is in the imported image, then zoom/center onto it."""
        if not self.use_imported or self.imported_bgr is None or not self.active_roi.get() or self.fw_ver < 14:
            return self.last_sensor_y.copy()
        src = cv2.flip(self.imported_bgr, 1) if self.img_mirror.get() else self.imported_bgr
        h, w = src.shape[:2]
        base = float(min(h, w))
        zoom = float(self.img_zoom.get())
        dx, dy = float(self.img_dx), float(self.img_dy)
        # Up to 2 coarse-to-fine passes so even small faces in wide photos lock tightly
        for _ in range(2):
            roi = crop_imported_view(src, zoom, dx, dy)
            y48 = self._make_sensor_y48(roi)
            self.ser.reset_input_buffer()
            self.ser.write(bytes([CMD_LOCATE]))
            self._send_frame_chunked(y48, "24")
            loc = self.ser.read(4)
            if len(loc) != 4 or not loc[3] or not loc[2]:
                break
            bx, by, bsz = loc[0], loc[1], loc[2]
            side = max(float(SENSOR_N), base / max(0.5, zoom))
            x0 = (w - side) / 2.0 - dx
            y0 = (h - side) / 2.0 - dy
            tcx = x0 + ((bx + bsz / 2.0) / float(FRAME_N)) * side
            tcy = y0 + ((by + bsz / 2.0) / float(FRAME_N)) * side
            new_side = (bsz / float(FRAME_N)) * side / 0.76
            zoom = min(4.0, max(0.5, base / max(float(SENSOR_N), new_side)))
            dx = (w / 2.0) - tcx
            dy = (h / 2.0) - tcy
            if bsz >= 18:
                break
        # Sync updated zoom/pan back to GUI on Tk main thread
        def _sync():
            self.img_zoom.set(round(zoom, 2))
            self.img_dx, self.img_dy = dx, dy
            self._on_img_zoom_change()
        self.root.after(0, _sync)
        roi = crop_imported_view(src, zoom, dx, dy)
        return self._make_sensor_y48(roi)

    def _send_train_frame(self, y48, cls):
        self.ser.reset_input_buffer()
        if self.fw_ver in (12, 15) or self.fw_ver >= 15:
            cmd, mode = TRAIN48_V12, "48v12"
        elif self.fw_ver >= 11:
            cmd, mode = TRAIN48, "48"
        elif self.fast:
            cmd, mode = TRAIN14, "14"
        else:
            cmd, mode = CMD_TRAIN, "24"
        self.ser.write(bytes([cmd, cls]))
        self._send_frame_chunked(y48, mode)
        res = self.ser.read(4)
        if len(res) != 4:
            raise RuntimeError("註冊回傳超時")
        return res

    def _format_train_detail(self, cnt):
        if self.legacy:
            return f"累計 {cnt} 筆"
        if self.fw_ver >= 13:
            return f"{cnt >> 5} 個代表向量，剩餘 {cnt & 31} 格"
        return f"{cnt // 16} 個代表向量，剩餘 {cnt % 16} 格"

    def _crop_box_gray(self, roi_bgr, bx, by, bsz, pad=BOX_PAD):
        h, w = roi_bgr.shape[:2]
        cx = (bx + bsz / 2.0) / float(FRAME_N) * w
        cy = (by + bsz / 2.0) / float(FRAME_N) * h
        side = (bsz / float(FRAME_N)) * min(h, w) * (1.0 + 2.0 * pad)
        side = max(float(SENSOR_N), min(float(min(h, w)), side))
        x0 = max(0, min(w - max(SENSOR_N, int(round(side))), int(round(cx - side / 2.0))))
        y0 = max(0, min(h - max(SENSOR_N, int(round(side))), int(round(cy - side / 2.0))))
        s_int = max(SENSOR_N, int(round(side)))
        return cv2.cvtColor(roi_bgr[y0:y0 + s_int, x0:x0 + s_int], cv2.COLOR_BGR2YUV)[:, :, 0]

    def on_train(self):
        if self.ser is None or self.last_sensor_y is None:
            self.status_var.set("請先確認串口已連線且有畫面")
            return
        cls = int(self.cls_var.get())
        y48_init = self.last_sensor_y.copy()
        roi_init = self.last_roi_bgr.copy() if self.last_roi_bgr is not None else None
        use_v16_stage1 = (self.fw_ver >= 16 and self.active_roi.get() and roi_init is not None)
        def task():
            t0=time.perf_counter()
            loc_g24 = None
            stage1_box = None
            if use_v16_stage1:
                bx, by, bsz, conf, loc_g24 = self._locate_24(roi_init)
                if not conf or not bsz:
                    self.last_box = None
                    self.last_conf = 0
                    return "未偵測到人臉，無法註冊"
                stage1_box = (bx, by, bsz)
                self.last_box = stage1_box
                self.last_conf = conf
                y48 = self._crop_box_to_y48(roi_init, bx, by, bsz)
            else:
                y48 = self._pic18_auto_frame_imported() if self.use_imported else y48_init
            res = self._send_train_frame(y48, cls)
            if not res[2]:
                self.last_box = None
                self.root.after(0, lambda f=y48.copy(), g=loc_g24: self._render_stages(f, None, g))
                return "未偵測到人臉，無法註冊" if self.fw_ver >= 14 else "舊版韌體拒絕輸入"
            disp_box = stage1_box if stage1_box is not None else (res[0], res[1], res[2])
            self.last_box = disp_box
            self.root.after(0, lambda f=y48.copy(), b=disp_box, g=loc_g24: self._render_stages(f, b, g))
            cnt = res[3]
            if cnt in (0, 254):
                return "EEPROM 已滿" if not cnt else "特徵無效或差異過大，未更新"
            detail = self._format_train_detail(cnt)
            return f"人 {cls} 註冊成功，{detail}（{(time.perf_counter()-t0)*1000:.0f} ms）"
        self._manual("註冊", task)

    def on_train_4shot(self):
        if self.ser is None or self.last_sensor_y is None:
            self.status_var.set("請先確認串口已連線且有畫面")
            return
        cls = int(self.cls_var.get())
        y48_init = self.last_sensor_y.copy()
        roi_init = self.last_roi_bgr.copy() if self.last_roi_bgr is not None else None
        use_v16_stage1 = (self.fw_ver >= 16 and self.active_roi.get() and roi_init is not None)
        def task():
            t0 = time.perf_counter()
            loc_g24 = None
            stage1_box = None
            if use_v16_stage1:
                bx, by, bsz, conf, loc_g24 = self._locate_24(roi_init)
                if not conf or not bsz:
                    self.last_box = None
                    self.last_conf = 0
                    return "未偵測到人臉，無法進行 4 視角註冊"
                stage1_box = (bx, by, bsz)
                self.last_box = stage1_box
                self.last_conf = conf
                face_gray = self._crop_box_gray(roi_init, bx, by, bsz)
            elif roi_init is not None and not (self.use_imported and self.active_roi.get()):
                face_gray = cv2.cvtColor(roi_init, cv2.COLOR_BGR2YUV)[:, :, 0]
            else:
                face_gray = self._pic18_auto_frame_imported() if self.use_imported else y48_init
            views = generate_4shot_id_views(face_gray)
            ok_cnt, last_cnt = 0, 0
            for v48 in views:
                res = self._send_train_frame(v48, cls)
                if not res[2]:
                    continue
                cnt = res[3]
                if cnt == 0:
                    break
                if cnt != 254:
                    ok_cnt += 1
                    last_cnt = cnt
            disp_box = stage1_box if stage1_box is not None else (0, 0, 24)
            self.last_box = disp_box
            self.root.after(0, lambda f=views[0].copy(), b=disp_box, g=loc_g24: self._render_stages(f, b, g))
            if ok_cnt == 0:
                return "EEPROM 已滿或特徵無效，4 視角註冊失敗"
            detail = self._format_train_detail(last_cnt)
            return f"人 {cls} 1-Shot 4視角強化註冊完成（{ok_cnt}/4，{detail}，{(time.perf_counter()-t0)*1000:.0f} ms）"
        self._manual("4視角強化註冊", task)

    def _predict(self, frame, full, force_stage2=False):
        t0=time.perf_counter()
        loc_g24 = None
        stage1_box = None
        if isinstance(frame, tuple):
            roi_bgr, y48_fallback = frame
            bx, by, bsz, conf, loc_g24 = self._locate_24(roi_bgr)
            if not conf or not bsz:
                self.last_box = None
                self.last_conf = 0
                self._prev_loc_box = None
                return "無人臉", None, (time.perf_counter() - t0) * 1000
            stage1_box = (bx, by, bsz)
            self.last_box = stage1_box
            self.last_conf = conf
            if not force_stage2:
                prev = self._prev_loc_box
                self._prev_loc_box = stage1_box
                stable = (prev is not None and abs(bx - prev[0]) <= 2 and abs(by - prev[1]) <= 2)
                ready = (conf >= PICO_FAST_CONF) or (conf >= PICO_CONF_TH and stable)
                if not ready:
                    return f"定位中 ({conf}%)", None, (time.perf_counter() - t0) * 1000
            y48 = self._crop_box_to_y48(roi_bgr, bx, by, bsz)
        else:
            y48 = frame

        if self.fw_ver == 19 and not full:
            early, g_ch, g_pct, glance_g24 = self._glance_24(y48)
            if early == 1:
                ms = (time.perf_counter() - t0) * 1000
                disp_box = stage1_box if stage1_box is not None else (0, 0, 24)
                self.last_box = disp_box
                self.root.after(0, lambda f=y48.copy(), b=disp_box, g=loc_g24: self._render_stages(f, b, g))
                name = "陌生人" if g_ch == "?" else f"人 {g_ch} [24G]"
                return name, g_pct, ms

        self.ser.reset_input_buffer()
        if self.fw_ver in (12, 15) or self.fw_ver >= 15:
            cmd, mode = PREDICT48_V12, "48v12"
        elif self.fw_ver >= 11:
            cmd = PREDICT48_FULL if full else PREDICT48
            mode = "48"
        elif self.fast and not full:
            cmd, mode = PREDICT14, "14"
        else:
            cmd, mode = CMD_PREDICT, "24"
        self.ser.write(bytes([cmd]))
        self._send_frame_chunked(y48, mode)
        res=self.ser.read(5)
        ms=(time.perf_counter()-t0)*1000
        if len(res)!=5:
            raise RuntimeError("辨識回傳超時")
        if not res[2]:
            self.last_box = None
            self.last_scores_text = ""
            self._apply_pic18_window_request(0, 0, 0)
            return "無人臉", None, ms
        if res[3] not in b"0123456789?" or res[4] > 100:
            raise RuntimeError("辨識封包異常")
        if self.fw_ver >= 22:
            self.ser.write(bytes([CMD_SCORES]))
            raw_sc = self.ser.read(10)
            if len(raw_sc) == 10:
                parts = [f"人{c} {b}%" for c, b in enumerate(raw_sc) if b <= 100]
                self.last_scores_text = "各類相似度: " + ("  ".join(parts) if parts else "(尚無註冊)")
            else:
                self.last_scores_text = ""
        else:
            self.last_scores_text = ""
        disp_box = stage1_box if stage1_box is not None else (res[0], res[1], res[2])
        self.last_box = disp_box
        if stage1_box is None:
            self._apply_pic18_window_request(res[0], res[1], res[2])
        self.root.after(0, lambda f=y48.copy(), b=disp_box, g=loc_g24: self._render_stages(f, b, g))
        name = "陌生人" if res[3] == 63 else "人 " + chr(res[3])
        return name, res[4], ms

    def on_predict(self):
        if self.ser is None or self.last_sensor_y is None:
            self.status_var.set("請先確認串口已連線且有畫面")
            return
        frame_init = self.last_sensor_y.copy()
        roi_init = self.last_roi_bgr.copy() if self.last_roi_bgr is not None else None
        use_v16_stage1 = (self.fw_ver >= 16 and self.active_roi.get() and roi_init is not None)
        full = self.full.get()
        self.live.set(False)
        def task():
            if use_v16_stage1:
                return self._predict((roi_init, frame_init), full, force_stage2=True)
            frame = self._pic18_auto_frame_imported() if self.use_imported else frame_init
            return self._predict(frame, full)
        self._manual("單次辨識", task)

    def on_reset(self):
        if self.ser is None:
            self.status_var.set("串口未連線")
            return
        def task():
            self.ser.reset_input_buffer()
            self.ser.write(bytes([CMD_RESET]))
            if self.ser.read(1)!=b"K":
                raise RuntimeError("清除失敗")
            self.last_scores_text = ""
            return "已清除 EEPROM 內全部模板"
        self.live.set(False)
        self._manual("清除",task)

    def on_close(self):
        self.closing=True
        self.pending=None
        if self.cap is not None:
            self.cap.release()
        # Finish the current packet before closing the port. Interrupting a
        # partial image would leave the PIC waiting for the remaining bytes.
        if self.ser and self.ser.is_open:
            try:
                self.ser.cancel_read()
            except Exception:
                pass
        def release_serial():
            if self.ser and self.ser.is_open:
                self.ser.close()
        self.executor.submit(release_serial)
        self.executor.shutdown(wait=False)
        self.root.destroy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PIC18F4520 Real-Time Face Recognition GUI")
    ap.add_argument("--port", type=str, default=None, help="Serial port path (or set PIC18_PORT)")
    ap.add_argument("--sim", action="store_true", help="Run bit-exact local PIC18 simulation without UART hardware")
    ap.add_argument("--slots", type=int, default=20, choices=(10, 20), help="EEPROM slot capacity in --sim mode (default 20)")
    args, _ = ap.parse_known_args()
    if args.port:
        PORT = args.port
    if args.sim:
        SIM_MODE = True
        SIM_SLOTS = args.slots
    root = tk.Tk()
    app = PIC18FaceApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
