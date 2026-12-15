"""Bit-exact Python offline simulation of the PIC18F4520 handwritten digit recognizer.

Mirrors:
- firmware/ink_map.c   (64x64 1-bit bitmap, Ink_Rect, Ink_Get)
- firmware/img_prep.c  (Img_PrepareMargin with divisor in {8, 16, 0})
- firmware/mlp_run.c   (INT8 MLP_Scores with L1_SHIFT=7, ReLU, clamp 0..127)
- firmware/weights.h   (parsed directly as single source of truth)
- firmware/main.c      (LCD_DrawPoint/Line, Rotate_Image, Score_Gap, Predict_Task)

Also provides an optional ctypes binding to libpic_ref.dylib (compiled directly
from the unmodified firmware C files) for bit-exact cross-checking.
"""

from __future__ import annotations

import ctypes
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIRMWARE_DIR = REPO_ROOT / "firmware"
WEIGHTS_H = FIRMWARE_DIR / "weights.h"
LIB_PATH = Path(__file__).resolve().parent / "libpic_ref.dylib"

INK_SIZE = 64
INK_BYTES = 512
IMG_SIZE = 8
IMG_PIXELS = 64
BRUSH_RADIUS = 2
MODES_DIVISORS = (8, 16, 0)


@dataclass(frozen=True)
class MLPWeights:
    in_dim: int
    hid_dim: int
    out_dim: int
    l1_shift: int
    w1: np.ndarray  # (16, 64) int8
    b1: np.ndarray  # (16,) int8
    w2: np.ndarray  # (10, 16) int8
    b2: np.ndarray  # (10,) int32


def load_weights_from_header(header_path: Path = WEIGHTS_H) -> MLPWeights:
    text = header_path.read_text(encoding="utf-8")

    def parse_define(name: str) -> int:
        m = re.search(rf"#define\s+{name}\s+(-?\d+)", text)
        if not m:
            raise ValueError(f"Missing #define {name} in {header_path}")
        return int(m.group(1))

    def parse_array(name: str) -> list[int]:
        m = re.search(rf"\b{name}\s*(?:\[[^\]]*\])+\s*=\s*\{{(.*?)\}};", text, re.S)
        if not m:
            raise ValueError(f"Missing array {name} in {header_path}")
        return [int(x) for x in re.findall(r"-?\d+", m.group(1))]

    in_dim = parse_define("IN_DIM")
    hid_dim = parse_define("HID_DIM")
    out_dim = parse_define("OUT_DIM")
    l1_shift = parse_define("L1_SHIFT")

    w1 = np.array(parse_array("W1"), dtype=np.int8).reshape(hid_dim, in_dim)
    b1 = np.array(parse_array("B1"), dtype=np.int8).reshape(hid_dim)
    w2 = np.array(parse_array("W2"), dtype=np.int8).reshape(out_dim, hid_dim)
    b2 = np.array(parse_array("B2"), dtype=np.int32).reshape(out_dim)
    return MLPWeights(in_dim, hid_dim, out_dim, l1_shift, w1, b1, w2, b2)


DEFAULT_WEIGHTS = load_weights_from_header()


def pack_bitmap_bytes(grid: np.ndarray) -> bytes:
    """Pack a (64, 64) binary grid into PIC's 512-byte LSB-first bitmap format."""
    g = (np.asarray(grid).reshape(INK_SIZE, INK_SIZE) != 0).astype(np.uint8)
    packed = np.packbits(g, axis=1, bitorder="little")
    return packed.tobytes()


def unpack_bitmap_bytes(data: bytes | bytearray | Sequence[int]) -> np.ndarray:
    """Unpack PIC's 512-byte LSB-first bitmap into a (64, 64) uint8 {0, 1} grid."""
    arr = np.frombuffer(bytes(data), dtype=np.uint8)
    if arr.size != INK_BYTES:
        raise ValueError(f"Expected {INK_BYTES} bytes, got {arr.size}")
    return np.unpackbits(arr.reshape(INK_SIZE, 8), axis=1, bitorder="little")


class InkCanvas:
    """Exact mirror of firmware/ink_map.c + LCD_DrawPoint/Line in firmware/main.c."""

    def __init__(self) -> None:
        self.grid = np.zeros((INK_SIZE, INK_SIZE), dtype=np.uint8)

    def clear(self) -> None:
        self.grid.fill(0)

    def ink_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if x0 > x1 or y0 > y1 or x1 < 0 or y1 < 0 or x0 >= 240 or y0 >= 320:
            return
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > 239:
            x1 = 239
        if y1 > 319:
            y1 = 319
        bx0 = (x0 + 40) // 5
        bx1 = (x1 + 40) // 5
        by0 = y0 // 5
        by1 = y1 // 5
        self.grid[by0 : by1 + 1, bx0 : bx1 + 1] = 1

    def draw_point(self, x: int, y: int) -> None:
        self.ink_rect(
            x - BRUSH_RADIUS,
            y - BRUSH_RADIUS,
            x + BRUSH_RADIUS,
            y + BRUSH_RADIUS,
        )

    def draw_line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        step = 0
        while True:
            if step == 0:
                self.draw_point(x0, y0)
            if x0 == x1 and y0 == y1:
                if step != 0:
                    self.draw_point(x0, y0)
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1
            if step >= 3:
                step = 0

    def to_bytes(self) -> bytes:
        return pack_bitmap_bytes(self.grid)


def img_prepare_margin(grid: np.ndarray, divisor: int) -> tuple[bool, np.ndarray]:
    """Exact mirror of firmware/img_prep.c::Img_PrepareMargin."""
    g = (np.asarray(grid).reshape(INK_SIZE, INK_SIZE) != 0).astype(np.uint8)
    out = np.zeros(IMG_PIXELS, dtype=np.uint8)

    ys, xs = np.nonzero(g)
    if xs.size == 0:
        return False, out

    xmin = int(xs.min())
    xmax = int(xs.max())
    ymin = int(ys.min())
    ymax = int(ys.max())

    w = xmax - xmin + 1
    h = ymax - ymin + 1
    span = w if w > h else h
    margin = 0 if divisor == 0 else (span + divisor - 1) // divisor
    cell = (span + 2 * margin + 7) // 8
    side = cell * 8
    left = xmin - (side - w) // 2
    top = ymin - (side - h) // 2
    area = cell * cell
    half_area = area // 2

    for y in range(IMG_SIZE):
        sy0 = top + y * cell
        sy1 = sy0 + cell
        cy0 = max(0, sy0)
        cy1 = min(INK_SIZE, sy1)
        for x in range(IMG_SIZE):
            sx0 = left + x * cell
            sx1 = sx0 + cell
            cx0 = max(0, sx0)
            cx1 = min(INK_SIZE, sx1)
            if cx0 < cx1 and cy0 < cy1:
                count = int(g[cy0:cy1, cx0:cx1].sum())
            else:
                count = 0
            out[y * IMG_SIZE + x] = (count * 16 + half_area) // area

    return True, out


def rotate_180(img: np.ndarray) -> np.ndarray:
    """Exact mirror of firmware/main.c::Rotate_Image."""
    return np.asarray(img, dtype=np.uint8).reshape(IMG_PIXELS)[::-1].copy()


def mlp_scores(
    img: np.ndarray | Sequence[int],
    weights: MLPWeights = DEFAULT_WEIGHTS,
) -> tuple[int, np.ndarray]:
    """Exact mirror of firmware/mlp_run.c::MLP_Scores."""
    x = np.asarray(img, dtype=np.int32).reshape(weights.in_dim)
    z1 = weights.b1.astype(np.int32) * 16 + weights.w1.astype(np.int32) @ x
    a1 = np.maximum(0, z1) >> weights.l1_shift
    hidden = np.minimum(127, a1).astype(np.int32)
    scores = weights.b2.astype(np.int32) + weights.w2.astype(np.int32) @ hidden
    best = int(np.argmax(scores))  # matches strict `acc > best_score` tie-breaking
    return best, scores


def score_gap(scores: np.ndarray | Sequence[int], best: int) -> int:
    """Exact mirror of firmware/main.c::Score_Gap."""
    s = np.asarray(scores, dtype=np.int32)
    second = 1 if best == 0 else 0
    for i in range(10):
        if i != best and s[i] > s[second]:
            second = i
    return int(s[best] - s[second])


@dataclass
class PredictResult:
    nonempty: bool
    best_digit: int
    best_mode: int
    best_gap: int
    mode_digits: list[int]
    mode_gaps: list[int]
    mode_scores: np.ndarray     # (3, 10) int32
    mode_imgs_raw: np.ndarray   # (3, 64) uint8
    mode_imgs: np.ndarray       # (3, 64) uint8
    best_img: np.ndarray        # (64,) uint8


def predict_multiscale(
    grid: np.ndarray,
    apply_rotate180: bool = True,
    divisors: Sequence[int] = MODES_DIVISORS,
    weights: MLPWeights = DEFAULT_WEIGHTS,
) -> PredictResult:
    """Exact mirror of firmware/main.c::Predict_Task."""
    mode_digits: list[int] = []
    mode_gaps: list[int] = []
    mode_scores = np.zeros((len(divisors), 10), dtype=np.int32)
    mode_imgs_raw = np.zeros((len(divisors), 64), dtype=np.uint8)
    mode_imgs = np.zeros((len(divisors), 64), dtype=np.uint8)

    best_mode = 0
    best_digit = 0
    best_gap = 0

    for mode, divisor in enumerate(divisors):
        ok, raw = img_prepare_margin(grid, divisor)
        if not ok:
            return PredictResult(
                nonempty=False,
                best_digit=0,
                best_mode=0,
                best_gap=0,
                mode_digits=[0] * len(divisors),
                mode_gaps=[0] * len(divisors),
                mode_scores=mode_scores,
                mode_imgs_raw=mode_imgs_raw,
                mode_imgs=mode_imgs,
                best_img=np.zeros(64, dtype=np.uint8),
            )
        img = rotate_180(raw) if apply_rotate180 else raw.copy()
        digit, scores = mlp_scores(img, weights=weights)
        gap = score_gap(scores, digit)

        mode_imgs_raw[mode] = raw
        mode_imgs[mode] = img
        mode_digits.append(digit)
        mode_gaps.append(gap)
        mode_scores[mode] = scores

        if mode == 0 or gap > best_gap:
            best_gap = gap
            best_mode = mode
            best_digit = digit

    return PredictResult(
        nonempty=True,
        best_digit=best_digit,
        best_mode=best_mode,
        best_gap=best_gap,
        mode_digits=mode_digits,
        mode_gaps=mode_gaps,
        mode_scores=mode_scores,
        mode_imgs_raw=mode_imgs_raw,
        mode_imgs=mode_imgs,
        best_img=mode_imgs[best_mode].copy(),
    )


class _CPicPredictResult(ctypes.Structure):
    _fields_ = [
        ("nonempty", ctypes.c_uint8),
        ("best_digit", ctypes.c_uint8),
        ("best_mode", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("best_gap", ctypes.c_int32),
        ("mode_digits", ctypes.c_uint8 * 3),
        ("_pad2", ctypes.c_uint8),
        ("mode_gaps", ctypes.c_int32 * 3),
        ("mode_scores", (ctypes.c_int32 * 10) * 3),
        ("mode_imgs_raw", (ctypes.c_uint8 * 64) * 3),
        ("mode_imgs", (ctypes.c_uint8 * 64) * 3),
        ("best_img", ctypes.c_uint8 * 64),
    ]


class CReferenceBridge:
    """ctypes bridge to libpic_ref.dylib compiled from unmodified firmware C files."""

    def __init__(self, lib_path: Path = LIB_PATH) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.pic_ink_clear.argtypes = []
        self._lib.pic_ink_rect.argtypes = [
            ctypes.c_int16,
            ctypes.c_int16,
            ctypes.c_int16,
            ctypes.c_int16,
        ]
        self._lib.pic_draw_point.argtypes = [ctypes.c_int16, ctypes.c_int16]
        self._lib.pic_draw_line.argtypes = [
            ctypes.c_int16,
            ctypes.c_int16,
            ctypes.c_int16,
            ctypes.c_int16,
        ]
        self._lib.pic_set_ink_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self._lib.pic_get_ink_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self._lib.pic_set_ink_grid.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self._lib.pic_get_ink_grid.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self._lib.pic_img_prepare_margin.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint8,
        ]
        self._lib.pic_img_prepare_margin.restype = ctypes.c_uint8
        self._lib.pic_mlp_scores.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.pic_mlp_scores.restype = ctypes.c_uint8
        self._lib.pic_predict_current_ink.argtypes = [
            ctypes.c_uint8,
            ctypes.POINTER(_CPicPredictResult),
        ]

    def ink_clear(self) -> None:
        self._lib.pic_ink_clear()

    def draw_point(self, x: int, y: int) -> None:
        self._lib.pic_draw_point(x, y)

    def draw_line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        self._lib.pic_draw_line(x0, y0, x1, y1)

    def set_ink_grid(self, grid: np.ndarray) -> None:
        g = np.ascontiguousarray((np.asarray(grid).reshape(4096) != 0).astype(np.uint8))
        self._lib.pic_set_ink_grid(g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def get_ink_grid(self) -> np.ndarray:
        out = np.zeros(4096, dtype=np.uint8)
        self._lib.pic_get_ink_grid(out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return out.reshape(INK_SIZE, INK_SIZE)

    def get_ink_bytes(self) -> bytes:
        out = np.zeros(INK_BYTES, dtype=np.uint8)
        self._lib.pic_get_ink_bytes(out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return out.tobytes()

    def set_ink_bytes(self, data: bytes) -> None:
        arr = np.frombuffer(data, dtype=np.uint8).copy()
        if arr.size != INK_BYTES:
            raise ValueError(f"Expected {INK_BYTES} bytes, got {arr.size}")
        self._lib.pic_set_ink_bytes(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def mlp_scores(self, img: np.ndarray | Sequence[int]) -> tuple[int, np.ndarray]:
        arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8).reshape(64))
        scores = np.zeros(10, dtype=np.int32)
        pred = self._lib.pic_mlp_scores(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return int(pred), scores

    def predict_grid(
        self, grid: np.ndarray, apply_rotate180: bool = True
    ) -> PredictResult:
        self.set_ink_grid(grid)
        res = _CPicPredictResult()
        self._lib.pic_predict_current_ink(1 if apply_rotate180 else 0, ctypes.byref(res))
        return PredictResult(
            nonempty=bool(res.nonempty),
            best_digit=int(res.best_digit),
            best_mode=int(res.best_mode),
            best_gap=int(res.best_gap),
            mode_digits=[int(res.mode_digits[i]) for i in range(3)],
            mode_gaps=[int(res.mode_gaps[i]) for i in range(3)],
            mode_scores=np.array(
                [[res.mode_scores[m][c] for c in range(10)] for m in range(3)],
                dtype=np.int32,
            ),
            mode_imgs_raw=np.array(
                [[res.mode_imgs_raw[m][p] for p in range(64)] for m in range(3)],
                dtype=np.uint8,
            ),
            mode_imgs=np.array(
                [[res.mode_imgs[m][p] for p in range(64)] for m in range(3)],
                dtype=np.uint8,
            ),
            best_img=np.array([res.best_img[p] for p in range(64)], dtype=np.uint8),
        )


def format_8x8(img: Iterable[int]) -> str:
    arr = list(img)
    lines = ["IMAGE 8x8"]
    for r in range(8):
        lines.append(" ".join(f"{arr[r * 8 + c]:2d}" for c in range(8)))
    return "\n".join(lines)
