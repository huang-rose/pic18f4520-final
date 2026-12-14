"""
PIC18F4520 Real-Time Handwritten Math Calculator — ILI9341 + XPT2046 Touch Reference (calc_uart.py)
Simulates an ILI9341 (320x240) + XPT2046 (12-bit SPI resistive touch) front-end:
  - 3-point median filter (XPT2046 resistive bounce rejection) + coordinate quantization (0..255 x 0..140)
  - Real-time PENIRQ pen-up trigger (320ms debounce -> live recognition after EVERY stroke!)
  - PIC18 runs 2-Layer LeNet-Tiny CNN (98.4% real MNIST) + Incremental Per-Char Cache + Iterative Shunting-Yard parser + Hardware Rig UI (OLED 128x64 + 7-Segment + Red/Black buttons)!
"""
import argparse
import os
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tkinter as tk
from tkinter import ttk
import serial

PORT = os.environ.get("PIC18_PORT", "/dev/cu.usbserial-1130")
DEFAULT_SIM = False
FW_DIR = Path(__file__).resolve().parent.parent / "firmware"
BAUD = 115200
CMD_PING    = 0xA0
CMD_PROFILE = 0xA5
CMD_EVAL    = 0xC1
CMD_CLEAR   = 0xC3

# ILI9341 320x240 (displayed 2x = 640x480):
#   Top LCD bar: 320x64 (640x128) | Bottom XPT2046 Touch Pad: 320x176 (640x352)
#   Uniform 1:1 mapping to PIC18 uint8 space: 256x141 (scale = 2.5 canvas px per PIC unit)
CANVAS_W = 640
CANVAS_H = 352
PIC_W = 256
PIC_H = 141
CANVAS_SCALE = CANVAS_W / float(PIC_W)  # 2.5 (1:1 square pixels!)
MAX_STROKES = 20
MAX_PTS_PER_STROKE = 14
MAX_TOTAL_PTS = 180


def xpt2046_median3(pts):
    """3-point median filter matching XPT2046 SPI resistive touch de-bounce."""
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        xs = sorted((pts[i - 1][0], pts[i][0], pts[i + 1][0]))
        ys = sorted((pts[i - 1][1], pts[i][1], pts[i + 1][1]))
        out.append((xs[1], ys[1]))
    out.append(pts[-1])
    return out


def pack_strokes_packet(strokes_canvas):
    """XPT2046-equivalent sampling: 3-pt median filter + distance dedup -> 0..255 x 0..140."""
    packed = []
    tot = 0
    for raw_pts in strokes_canvas[:MAX_STROKES]:
        if not raw_pts:
            continue
        pts = xpt2046_median3(raw_pts)
        filt = [pts[0]]
        for x, y in pts[1:]:
            lx, ly = filt[-1]
            if (x - lx) ** 2 + (y - ly) ** 2 >= 9:
                filt.append((x, y))
        if len(filt) > MAX_PTS_PER_STROKE:
            step = (len(filt) - 1) / float(MAX_PTS_PER_STROKE - 1)
            filt = [filt[int(round(i * step))] for i in range(MAX_PTS_PER_STROKE)]
        if tot + len(filt) > MAX_TOTAL_PTS:
            filt = filt[:max(0, MAX_TOTAL_PTS - tot)]
        if not filt:
            break
        qpts = [(max(0, min(PIC_W - 1, int(round(x / CANVAS_SCALE)))),
                 max(0, min(PIC_H - 1, int(round(y / CANVAS_SCALE))))) for x, y in filt]
        packed.append(qpts)
        tot += len(qpts)

    buf = bytearray([CMD_EVAL, len(packed)])
    for qpts in packed:
        buf.append(len(qpts))
        for qx, qy in qpts:
            buf.append(qx)
            buf.append(qy)
    return bytes(buf), len(packed), tot


def format_fixed_x100(val_x100):
    sign = "-" if val_x100 < 0 else ""
    av = abs(val_x100)
    whole, frac = divmod(av, 100)
    if frac == 0:
        return f"{sign}{whole}"
    if frac % 10 == 0:
        return f"{sign}{whole}.{frac // 10}"
    return f"{sign}{whole}.{frac:02d}"


# Exact 5x7 font & SH1106/SSD1306 renderer ported bit-for-bit from calc_main.c
_OLED_GLYPHS = {
    "0": (0x3E, 0x51, 0x49, 0x45, 0x3E), "1": (0x00, 0x42, 0x7F, 0x40, 0x00),
    "2": (0x42, 0x61, 0x51, 0x49, 0x46), "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10), "5": (0x27, 0x45, 0x45, 0x45, 0x39),
    "6": (0x3C, 0x4A, 0x49, 0x49, 0x30), "7": (0x01, 0x71, 0x09, 0x05, 0x03),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36), "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    "+": (0x08, 0x08, 0x3E, 0x08, 0x08), "-": (0x08, 0x08, 0x08, 0x08, 0x08),
    "*": (0x14, 0x08, 0x3E, 0x08, 0x14), "/": (0x20, 0x10, 0x08, 0x04, 0x02),
    "(": (0x00, 0x1C, 0x22, 0x41, 0x00), ")": (0x00, 0x41, 0x22, 0x1C, 0x00),
    ".": (0x00, 0x60, 0x60, 0x00, 0x00), "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41), "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22), "A": (0x7E, 0x11, 0x11, 0x11, 0x7E),
    "L": (0x7F, 0x40, 0x40, 0x40, 0x40), "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00), "V": (0x1F, 0x20, 0x40, 0x20, 0x1F),
    "P": (0x7F, 0x09, 0x09, 0x09, 0x06), " ": (0x00, 0x00, 0x00, 0x00, 0x00),
}


def _stretch_lo(b: int) -> int:
    r = 0
    if b & 1: r |= 0x03
    if b & 2: r |= 0x0C
    if b & 4: r |= 0x30
    if b & 8: r |= 0xC0
    return r


def _stretch_hi(b: int) -> int:
    r = 0
    if b & 16: r |= 0x03
    if b & 32: r |= 0x0C
    if b & 64: r |= 0x30
    if b & 128: r |= 0xC0
    return r


def _oled_draw_str(bmp: np.ndarray, page: int, col: int, s: str):
    c = col
    for ch in s:
        if c > 122:
            break
        g = _OLED_GLYPHS.get(ch, _OLED_GLYPHS[" "])
        for i in range(5):
            byte = g[i]
            for bit in range(8):
                if (byte >> bit) & 1:
                    bmp[page * 8 + bit, c + i] = 1
        c += 6


def _oled_draw_str2x(bmp: np.ndarray, page: int, col: int, s: str):
    for half in range(2):
        c = col
        p = page + half
        for ch in s:
            if c > 116:
                break
            g = _OLED_GLYPHS.get(ch, _OLED_GLYPHS[" "])
            for i in range(5):
                v = _stretch_hi(g[i]) if half else _stretch_lo(g[i])
                for bit in range(8):
                    if (v >> bit) & 1:
                        bmp[p * 8 + bit, c + 2 * i] = 1
                        bmp[p * 8 + bit, c + 2 * i + 1] = 1
            c += 12


def render_oled_bitmap(mode: str = "boot", expr: str = "", status: int = 0, val_x100: int = 0) -> np.ndarray:
    """Return 64x128 uint8 OLED bitmap matching calc_main.c oled_show_boot / oled_show_result."""
    bmp = np.zeros((64, 128), dtype=np.uint8)
    if mode == "boot":
        _oled_draw_str2x(bmp, 1, 10, "PIC18")
        _oled_draw_str2x(bmp, 4, 10, "CALC")
        return bmp
    _oled_draw_str(bmp, 0, 0, "CALC")
    _oled_draw_str(bmp, 2, 0, expr)
    if status == 0:
        _oled_draw_str2x(bmp, 5, 0, f"= {format_fixed_x100(val_x100)}")
    elif status == 2:
        _oled_draw_str2x(bmp, 5, 0, "DIV 0")
    else:
        _oled_draw_str2x(bmp, 5, 0, "ERR")
    return bmp


# Common-anode 7-segment display map (a, b, c, d, e, f, g) matching RD4..RD7, RB3..RB5
_SEG7_MAP = {
    "0": (1, 1, 1, 1, 1, 1, 0), "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1), "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1), "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1), "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1), "9": (1, 1, 1, 1, 0, 1, 1),
    "-": (0, 0, 0, 0, 0, 0, 1), "E": (1, 0, 0, 1, 1, 1, 1),
    " ": (0, 0, 0, 0, 0, 0, 0),
}


class SevenSegCanvas(tk.Canvas):
    """Hardware-faithful common-anode 7-segment LED widget."""

    def __init__(self, master):
        super().__init__(master, width=76, height=112, bg="#140707",
                         highlightthickness=2, highlightbackground="#3a1616")
        polys = [
            (18, 12, 58, 12, 52, 20, 24, 20),   # a
            (60, 14, 66, 20, 62, 52, 54, 46),   # b
            (54, 58, 62, 54, 58, 92, 50, 86),   # c
            (16, 90, 52, 90, 56, 98, 12, 98),   # d
            (12, 56, 20, 60, 16, 88, 8, 92),    # e
            (16, 16, 24, 22, 20, 48, 12, 52),   # f
            (18, 50, 52, 50, 56, 54, 52, 58, 18, 58, 14, 54),  # g
        ]
        self._segs = [self.create_polygon(*pts, fill="#2c0e0e", outline="#1a0808") for pts in polys]
        self._dp = self.create_oval(62, 92, 70, 100, fill="#2c0e0e", outline="#1a0808")
        self.set_char("-")

    def set_char(self, ch: str, dot: bool = False):
        bits = _SEG7_MAP.get(ch, _SEG7_MAP[" "])
        for sid, on in zip(self._segs, bits):
            self.itemconfig(sid, fill="#ff3b30" if on else "#2c0e0e")
        self.itemconfig(self._dp, fill="#ff3b30" if dot else "#2c0e0e")


class TactileButton(tk.Canvas):
    """Physical round push button (Red Predict RB2 / Black Clear RB1) with press travel."""

    def __init__(self, master, label: str, fill: str, pressed_fill: str, command):
        super().__init__(master, width=108, height=96, bg="#18221d", highlightthickness=0, cursor="hand2")
        self._fill = fill
        self._pressed_fill = pressed_fill
        self._command = command
        # Bezel + 3D cap
        self.create_oval(22, 10, 86, 74, fill="#0b0e12", outline="#3c4654", width=2)
        self._cap = self.create_oval(27, 13, 81, 67, fill=fill, outline="#7a8494", width=1)
        self._gloss = self.create_arc(33, 18, 75, 58, start=40, extent=100, style=tk.ARC, outline="#ffffff", width=2)
        self.create_text(54, 85, text=label, fill="#d7e3dc", font=("Menlo", 9, "bold"))
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, _e):
        self.itemconfig(self._cap, fill=self._pressed_fill)
        self.move(self._cap, 0, 2)
        self.move(self._gloss, 0, 2)

    def _on_release(self, _e):
        self.itemconfig(self._cap, fill=self._fill)
        self.coords(self._cap, 27, 13, 81, 67)
        self.coords(self._gloss, 33, 18, 75, 58)
        if self._command:
            self._command()


class LocalPIC18Sim:
    """Persistent host process running the EXACT calc_main.c (preserves PIC18 incremental cache!)."""
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        pic = FW_DIR
        src = (pic / "calc_main.c").read_text()
        src = "#include <stdio.h>\n#include <stdlib.h>\n" + src[src.index("#include <stdint.h>"):]
        src = src[:src.index("static void uart_init")] + """
static uint8_t uart_rx(void) { int c = getchar(); if (c < 0) exit(0); return (uint8_t)c; }
static void uart_tx(uint8_t b) { putchar(b); fflush(stdout); }
""" + src[src.index("// ---- Minimal 1.3"):]
        src = src[:src.index("void main(void)")] + "int main(void) {\n    cache_clear();\n" + src[src.index("    while (1) {"):]
        self.exe = Path(self._tmp.name) / "calc_sim"
        subprocess.run(["cc", "-O2", "-I", str(pic), "-x", "c", "-", "-o", str(self.exe)],
                       input=src, text=True, check=True)
        self.proc = subprocess.Popen([str(self.exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise RuntimeError("模擬器已結束")
            buf.extend(chunk)
        return bytes(buf)

    def ping(self):
        self.proc.stdin.write(bytes([CMD_PING])); self.proc.stdin.flush()
        return self._read_exact(1)

    def clear(self):
        self.proc.stdin.write(bytes([CMD_CLEAR])); self.proc.stdin.flush()
        return self._read_exact(1)

    def eval_packet(self, pkt):
        self.proc.stdin.write(pkt); self.proc.stdin.flush()
        ack = self._read_exact(1)
        nc_b = self._read_exact(1)
        body = self._read_exact(nc_b[0] * 5 + 5)
        return ack + nc_b + body

    def profile(self):
        self.proc.stdin.write(bytes([CMD_PROFILE])); self.proc.stdin.flush()
        return self._read_exact(6)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class PIC18CalcApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PIC18F4520 即時手寫計算機（ILI9341 + XPT2046 參考架構）")
        self.ser = None
        self.sim = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.pending_eval = False
        self.eval_epoch = 0
        self.use_sim = tk.BooleanVar(value=DEFAULT_SIM)
        self.live_pen = tk.BooleanVar(value=True)
        self._auto_after = None

        self.strokes = []
        self.stroke_items = []
        self.cur_stroke = None
        self.cur_flat = None
        self.cur_line_id = None
        self.overlay_ids = []

        self._build_ui()
        self.on_connect()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        bar = ttk.Frame(main)
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(bar, text="連線 PIC18", command=self.on_connect).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(bar, text="本地模擬 PIC18", variable=self.use_sim,
                        command=self._on_mode_toggle).pack(side=tk.LEFT, padx=8)
        ttk.Checkbutton(bar, text="XPT2046 抬筆即時辨識 (320ms)", variable=self.live_pen).pack(side=tk.LEFT, padx=8)
        self.status_var = tk.StringVar(value="初始化中...")
        ttk.Label(bar, textvariable=self.status_var, font=("Helvetica", 11, "bold")).pack(side=tk.RIGHT)

        # Main layout: Left = ILI9341 TFT LCD + XPT2046 Touch Pad | Right = Hardware OLED + 7-Seg + Physical Buttons
        body = ttk.Frame(main)
        body.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ILI9341 TFT LCD Display Area (dark TFT header + pure black active touch canvas)
        lcd = tk.Frame(left, bg="#070b12", highlightbackground="#2d4a7c", highlightthickness=2, padx=12, pady=8)
        lcd.pack(fill=tk.X, pady=(0, 6))
        tk.Label(lcd, text="ILI9341 320×240 TFT + XPT2046 Touch  ·  2L LeNet-Tiny CNN + 增量快取",
                 bg="#070b12", fg="#6ea8fe", font=("Menlo", 10)).pack(anchor="w")
        lcd_row = tk.Frame(lcd, bg="#070b12")
        lcd_row.pack(fill=tk.X, pady=(4, 0))
        self.expr_var = tk.StringVar(value="在黑色觸控螢幕手寫算式 (0–9 + - × ÷ ( ) . =)")
        self.ans_var = tk.StringVar(value="")
        tk.Label(lcd_row, textvariable=self.expr_var, bg="#070b12", fg="#ffffff",
                 font=("Menlo", 19)).pack(side=tk.LEFT)
        tk.Label(lcd_row, textvariable=self.ans_var, bg="#070b12", fg="#48d69c",
                 font=("Menlo", 24, "bold")).pack(side=tk.RIGHT)

        # Authentic ILI9341 BLACK (#000000) screen + WHITE (#ffffff) ink strokes
        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H, bg="#000000",
                                highlightthickness=3, highlightbackground="#2d4a7c", cursor="pencil")
        self.canvas.pack()
        self.canvas.create_line(0, CANVAS_H // 2, CANVAS_W, CANVAS_H // 2, fill="#1f2937", dash=(4, 6))
        self.canvas.bind("<ButtonPress-1>", self._on_down)
        self.canvas.bind("<B1-Motion>", self._on_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)

        btns = ttk.Frame(left)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="復原上一筆 (Backspace)", command=self.on_undo).pack(side=tk.LEFT, padx=3)
        self.info_var = tk.StringVar(value="0 筆畫")
        ttk.Label(btns, textvariable=self.info_var, font=("Menlo", 11)).pack(side=tk.RIGHT)

        # Right-hand Hardware Rig Simulation Panel (OLED + 7-Seg + Red/Black Tactile Switches)
        rig = tk.Frame(body, bg="#18221d", highlightbackground="#2f4538", highlightthickness=2, padx=12, pady=10)
        rig.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        tk.Label(rig, text="實體硬體模擬面板", bg="#18221d", fg="#9adbb8",
                 font=("Helvetica", 12, "bold")).pack(anchor="w", pady=(0, 8))

        tk.Label(rig, text="1.3\" I2C OLED (128×64)", bg="#18221d", fg="#b8c9bf",
                 font=("Menlo", 10)).pack(anchor="w")
        self.oled_lbl = tk.Label(rig, bg="#040810", highlightbackground="#38495c", highlightthickness=2)
        self.oled_lbl.pack(pady=(3, 12))
        self._oled_photo = None
        self._update_oled("boot")

        seg_box = tk.Frame(rig, bg="#18221d")
        seg_box.pack(fill=tk.X, pady=(0, 12))
        tk.Label(seg_box, text="共陽極七段顯示器\n(RD4..7 / RB3..5)", bg="#18221d", fg="#b8c9bf",
                 font=("Menlo", 10), justify=tk.LEFT).pack(side=tk.LEFT, anchor="n")
        self.seg7 = SevenSegCanvas(seg_box)
        self.seg7.pack(side=tk.RIGHT)

        tk.Label(rig, text="實體按鍵 (Active Low)", bg="#18221d", fg="#b8c9bf",
                 font=("Menlo", 10)).pack(anchor="w", pady=(2, 4))
        sw_row = tk.Frame(rig, bg="#18221d")
        sw_row.pack()
        TactileButton(sw_row, "PREDICT (RB2)", "#d93025", "#8c1911", self.on_eval).pack(side=tk.LEFT, padx=4)
        TactileButton(sw_row, "CLEAR (RB1)", "#2c313a", "#111317", self.on_clear).pack(side=tk.LEFT, padx=4)

        self.root.bind("<Return>", lambda _e: self.on_eval())
        self.root.bind("<space>", lambda _e: self.on_eval())
        self.root.bind("<BackSpace>", lambda _e: self.on_undo())
        self.root.bind("<Escape>", lambda _e: self.on_clear())

    def _update_oled(self, mode: str, expr: str = "", status: int = 0, val_x100: int = 0):
        bmp = render_oled_bitmap(mode, expr, status, val_x100)
        up = np.repeat(np.repeat(bmp, 2, axis=0), 2, axis=1)  # 128x256 (HxW)
        rgb = np.empty((128, 256, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.where(up, 126, 5)
        rgb[:, :, 1] = np.where(up, 232, 10)
        rgb[:, :, 2] = np.where(up, 250, 18)
        ppm = b"P6\n256 128\n255\n" + rgb.tobytes()
        self._oled_photo = tk.PhotoImage(data=ppm, format="PPM")
        self.oled_lbl.config(image=self._oled_photo)

    def _on_mode_toggle(self):
        if self.use_sim.get():
            if self.sim is None:
                self.sim = LocalPIC18Sim()
            self.status_var.set("本地模擬 PIC18（2L CNN + 增量快取）")
        else:
            self.on_connect()

    def on_connect(self):
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.ser = serial.Serial(PORT, BAUD, timeout=0.8, write_timeout=2)
            time.sleep(0.15)
            self.ser.reset_input_buffer()
            self.ser.write(bytes([CMD_PING]))
            if self.ser.read(1) == b"C":
                self.ser.timeout = 4.0
                self.use_sim.set(False)
                self.status_var.set(f"已連線 PIC18 計算機 ({PORT} @ {BAUD})")
                return
            self.ser.close()
            self.ser = None
            raise RuntimeError("未收到計算機回應 'C'")
        except Exception as e:
            self.ser = None
            if self.sim is None:
                self.sim = LocalPIC18Sim()
            self.use_sim.set(True)
            self.status_var.set(f"未連到實體板，已切至本地模擬 ({e})")

    def _clear_overlays(self):
        for oid in self.overlay_ids:
            self.canvas.delete(oid)
        self.overlay_ids.clear()

    def _on_down(self, event):
        if self._auto_after:
            self.root.after_cancel(self._auto_after)
            self._auto_after = None
        x = max(0, min(CANVAS_W - 1, event.x))
        y = max(0, min(CANVAS_H - 1, event.y))
        self.cur_stroke = [(x, y)]
        self.cur_flat = [x, y, x + 1, y]
        self.strokes.append(self.cur_stroke)
        lid = self.canvas.create_line(*self.cur_flat, fill="#ffffff", width=6,
                                      capstyle=tk.ROUND, joinstyle=tk.ROUND)
        self.cur_line_id = lid
        self.stroke_items.append(lid)

    def _on_move(self, event):
        if self.cur_stroke is None:
            return
        x = max(0, min(CANVAS_W - 1, event.x))
        y = max(0, min(CANVAS_H - 1, event.y))
        lx, ly = self.cur_stroke[-1]
        if (x - lx) ** 2 + (y - ly) ** 2 >= 9:
            self.cur_stroke.append((x, y))
            if len(self.cur_stroke) == 2:
                self.cur_flat = [lx, ly, x, y]
            else:
                self.cur_flat.extend((x, y))
            self.canvas.coords(self.cur_line_id, *self.cur_flat)

    def _on_up(self, _event):
        self.cur_stroke = None
        self.cur_flat = None
        self.cur_line_id = None
        self.info_var.set(f"{len(self.strokes)} 筆畫")
        if self.live_pen.get() and self.strokes:
            self._auto_after = self.root.after(320, self.on_eval)

    def on_undo(self):
        if not self.strokes:
            return
        self.eval_epoch += 1
        self.strokes.pop()
        self.canvas.delete(self.stroke_items.pop())
        self._clear_overlays()
        self.info_var.set(f"{len(self.strokes)} 筆畫")
        if self.live_pen.get() and self.strokes:
            self.on_eval()

    def on_clear(self):
        if self._auto_after:
            self.root.after_cancel(self._auto_after)
            self._auto_after = None
        self.eval_epoch += 1
        self.pending_eval = False
        self.strokes.clear()
        self.stroke_items.clear()
        self.cur_stroke = None
        self.cur_flat = None
        self.cur_line_id = None
        self.overlay_ids.clear()
        self.canvas.delete("all")
        self.canvas.create_line(0, CANVAS_H // 2, CANVAS_W, CANVAS_H // 2, fill="#1f2937", dash=(4, 6))
        self.info_var.set("0 筆畫")
        self.expr_var.set("在黑色觸控螢幕手寫算式 (0–9 + - × ÷ ( ) . =)")
        self.ans_var.set("")
        self._update_oled("boot")
        self.seg7.set_char("-")
        use_sim = self.use_sim.get()
        def _do_clear():
            if use_sim and self.sim is not None:
                self.sim.clear()
            elif self.ser and self.ser.is_open:
                self.ser.reset_input_buffer()
                self.ser.write(bytes([CMD_CLEAR]))
                self.ser.read(1)
        self.executor.submit(_do_clear)

    def _parse_reply(self, raw):
        if not raw or raw[0:1] != b"A":
            raise RuntimeError(f"未收到 ACK: {raw[:2]!r}")
        n_chars = raw[1]
        pos = 2
        chars = []
        for _ in range(n_chars):
            ch = chr(raw[pos])
            x0, y0, x1, y1 = raw[pos + 1], raw[pos + 2], raw[pos + 3], raw[pos + 4]
            chars.append((ch, x0, y0, x1, y1))
            pos += 5
        status = raw[pos]
        val_x100 = struct.unpack("<i", raw[pos + 1:pos + 5])[0]
        return chars, status, val_x100

    def on_eval(self):
        self._auto_after = None
        if not self.strokes:
            return
        if self.busy:
            self.pending_eval = True
            return
        self.busy = True
        self.pending_eval = False
        epoch = self.eval_epoch
        snap = [list(s) for s in self.strokes]
        pkt, ns, np_tot = pack_strokes_packet(snap)
        use_sim = self.use_sim.get() or (self.ser is None)

        def _worker():
            t0 = time.perf_counter()
            cnn_info = ""
            try:
                if use_sim:
                    if self.sim is None:
                        self.sim = LocalPIC18Sim()
                    raw = self.sim.eval_packet(pkt)
                    prof = self.sim.profile()
                    cnn_info = f" · CNN {prof[4]}/{prof[5]} 字"
                else:
                    self.ser.reset_input_buffer()
                    self.ser.write(pkt)
                    ack = self.ser.read(1)
                    if ack != b"A":
                        raise RuntimeError(f"ACK 異常: {ack!r}")
                    nc_b = self.ser.read(1)
                    if len(nc_b) != 1:
                        raise RuntimeError("回傳超時")
                    n_chars = nc_b[0]
                    body = self.ser.read(n_chars * 5 + 5)
                    if len(body) != n_chars * 5 + 5:
                        raise RuntimeError("封包不完整")
                    raw = ack + nc_b + body
                    self.ser.write(bytes([CMD_PROFILE]))
                    prof = self.ser.read(6)
                    if len(prof) == 6 and prof[0:1] == b"C":
                        ticks = prof[2] | (prof[3] << 8)
                        cnn_info = f" · PIC {ticks * 0.032:.0f} ms (CNN {prof[4]}/{prof[5]} 字)"
                ms = (time.perf_counter() - t0) * 1000.0
                chars, status, val_x100 = self._parse_reply(raw)
                self.root.after(0, lambda: self._on_eval_done(
                    epoch, chars, status, val_x100, ns, np_tot, ms, cnn_info, use_sim, None))
            except Exception as e:
                err = str(e)
                self.root.after(0, lambda: self._on_eval_done(
                    epoch, None, 1, 0, ns, np_tot, 0.0, "", use_sim, err))

        self.executor.submit(_worker)

    def _on_eval_done(self, epoch, chars, status, val_x100, ns, np_tot, ms, cnn_info, use_sim, err):
        self.busy = False
        if epoch == self.eval_epoch:
            if err is not None:
                self.expr_var.set(f"通訊錯誤: {err}")
                self.ans_var.set("")
            else:
                self._clear_overlays()
                expr = "".join(c[0] for c in chars)
                for ch, x0, y0, x1, y1 in chars:
                    oid1 = self.canvas.create_rectangle(
                        x0 * CANVAS_SCALE - 2, y0 * CANVAS_SCALE - 2,
                        x1 * CANVAS_SCALE + 2, y1 * CANVAS_SCALE + 2,
                        outline="#48d69c", width=1, dash=(3, 2)
                    )
                    oid2 = self.canvas.create_text(
                        (x0 + x1) * 0.5 * CANVAS_SCALE, max(14, y0 * CANVAS_SCALE - 14),
                        text=ch, fill="#48d69c", font=("Menlo", 14, "bold")
                    )
                    self.overlay_ids.extend([oid1, oid2])

                pretty = expr.replace("*", "×").replace("/", "÷")
                self.expr_var.set(pretty if pretty else "(空)")
                if status == 0:
                    self.ans_var.set(f"= {format_fixed_x100(val_x100)}")
                    self.seg7.set_char(str((abs(val_x100) // 100) % 10), dot=(val_x100 % 100 != 0))
                elif status == 2:
                    self.ans_var.set("= DIV 0")
                    self.seg7.set_char("E")
                else:
                    self.ans_var.set("…")
                    self.seg7.set_char("-")
                self._update_oled("result", expr, status, val_x100)
                tag = "模擬" if use_sim else "PIC18"
                self.info_var.set(f"{ns} 筆 / {np_tot} 點 · {tag} {ms:.1f} ms{cnn_info}")
        if self.pending_eval and self.strokes:
            self.pending_eval = False
            self.on_eval()

    def on_close(self):
        self.executor.shutdown(wait=False)
        if self.sim:
            self.sim.close()
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.root.destroy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PIC18F4520 Handwritten Math Calculator (ILI9341+XPT2046 Virtual Touch Pad)")
    ap.add_argument("--port", type=str, default=None, help="Serial port path (or set PIC18_PORT)")
    ap.add_argument("--sim", action="store_true", help="Start directly in local C simulation mode (no UART hardware required)")
    args, _ = ap.parse_known_args()
    if args.port:
        PORT = args.port
    if args.sim:
        DEFAULT_SIM = True
    root = tk.Tk()
    app = PIC18CalcApp(root)
    root.mainloop()
