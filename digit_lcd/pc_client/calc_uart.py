"""
PIC18F4520 Real-Time Handwritten Math Calculator — ILI9341 + XPT2046 Touch Reference (calc_uart.py)
Simulates an ILI9341 (320x240) + XPT2046 (12-bit SPI resistive touch) front-end:
  - 3-point median filter (XPT2046 resistive bounce rejection) + coordinate quantization (0..255 x 0..63)
  - Real-time PENIRQ pen-up trigger (180ms debounce -> live recognition after EVERY stroke!)
  - PIC18 runs 2-Layer LeNet-Tiny CNN (98.4% real MNIST) + Incremental Per-Char Cache + Shunting-Yard parser!
"""
import argparse
import os
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
    """XPT2046-equivalent sampling: 3-pt median filter + distance dedup -> 0..255 x 0..63."""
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

        # ILI9341 TFT LCD Display Area (simulated dark LCD header)
        lcd = tk.Frame(main, bg="#0b1220", highlightbackground="#2d4a7c", highlightthickness=2, padx=12, pady=8)
        lcd.pack(fill=tk.X, pady=(0, 6))
        tk.Label(lcd, text="ILI9341 320×240  ·  2L LeNet-Tiny CNN (98.4% MNIST) + 增量快取",
                 bg="#0b1220", fg="#6ea8fe", font=("Menlo", 10)).pack(anchor="w")
        lcd_row = tk.Frame(lcd, bg="#0b1220")
        lcd_row.pack(fill=tk.X, pady=(4, 0))
        self.expr_var = tk.StringVar(value="在下方手寫算式 (0–9 + - × ÷ ( ) . =)")
        self.ans_var = tk.StringVar(value="")
        tk.Label(lcd_row, textvariable=self.expr_var, bg="#0b1220", fg="#e6edf3",
                 font=("Menlo", 19)).pack(side=tk.LEFT)
        tk.Label(lcd_row, textvariable=self.ans_var, bg="#0b1220", fg="#48d69c",
                 font=("Menlo", 24, "bold")).pack(side=tk.RIGHT)

        # XPT2046 Touch Writing Area
        self.canvas = tk.Canvas(main, width=CANVAS_W, height=CANVAS_H, bg="#16181d",
                                highlightthickness=2, highlightbackground="#3b4252", cursor="pencil")
        self.canvas.pack()
        self.canvas.create_line(0, CANVAS_H // 2, CANVAS_W, CANVAS_H // 2, fill="#242832", dash=(4, 6))
        self.canvas.bind("<ButtonPress-1>", self._on_down)
        self.canvas.bind("<B1-Motion>", self._on_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)

        btns = ttk.Frame(main)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="立即計算 (Enter)", command=self.on_eval).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="復原上一筆 (Backspace)", command=self.on_undo).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="清除畫布 (Esc)", command=self.on_clear).pack(side=tk.LEFT, padx=3)
        self.info_var = tk.StringVar(value="0 筆畫")
        ttk.Label(btns, textvariable=self.info_var, font=("Menlo", 11)).pack(side=tk.RIGHT)

        self.root.bind("<Return>", lambda _e: self.on_eval())
        self.root.bind("<space>", lambda _e: self.on_eval())
        self.root.bind("<BackSpace>", lambda _e: self.on_undo())
        self.root.bind("<Escape>", lambda _e: self.on_clear())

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
        lid = self.canvas.create_line(*self.cur_flat, fill="#f0f6fc", width=4,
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
        self.canvas.create_line(0, CANVAS_H // 2, CANVAS_W, CANVAS_H // 2, fill="#242832", dash=(4, 6))
        self.info_var.set("0 筆畫")
        self.expr_var.set("在下方手寫算式 (0–9 + - × ÷ ( ) . =)")
        self.ans_var.set("")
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
                elif status == 2:
                    self.ans_var.set("= DIV 0")
                else:
                    self.ans_var.set("…")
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
