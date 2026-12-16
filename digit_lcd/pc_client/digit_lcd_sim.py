"""
PIC18F4520 Physical Touch LCD Local Hardware Simulator (digit_lcd_sim.py)
Runs the EXACT compiled C firmware (ink_map.c + img_prep.c + cnn_run.c + digit_model.h / mlp_run.c + weights.h):
  - 2.4" ILI9341 240x320 TFT Touch LCD (rendered at 1.5x = 360x480, black canvas + white strokes)
  - Common-Anode 7-Segment LED (RD4..7 / RB3..5)
  - Red PREDICT (RB2) & Black CLEAR (RB1) tactile push buttons
  - Model switch: 16x16 2-Layer LeNet-Tiny INT8 CNN (100% N=50) vs 8x8 exact multi-scale MLP (88% N=50)
  - Live 16x16 / 8x8 model-input preview, 0..9 logit bars, UART log, and N=50 real PIC sample loader
"""
import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import tkinter as tk
from tkinter import ttk

PC_DIR = Path(__file__).resolve().parent
ROOT_DIR = PC_DIR.parent
FW_DIR = ROOT_DIR / "firmware"
DATA_PATH = ROOT_DIR / "dataset" / "handwritten_data.jsonl"

if str(PC_DIR) not in sys.path:
    sys.path.insert(0, str(PC_DIR))
from calc_uart import SevenSegCanvas, TactileButton

LCD_W, LCD_H = 240, 320
DISP_SCALE = 1.5
CANVAS_W = int(LCD_W * DISP_SCALE)  # 360
CANVAS_H = int(LCD_H * DISP_SCALE)  # 480


class NativeDigitLCDSim:
    """Compiles and drives the actual PIC18 C firmware (ink_map + img_prep + cnn_run + mlp_run)."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        td = Path(self._tmp.name)
        bridge_c = td / "digit_sim_bridge.c"
        bridge_c.write_text('''
#include <stdint.h>
#include <string.h>
#include "ink_map.h"
#include "img_prep.h"
#include "cnn_run.h"
#include "mlp_run.h"

void sim_clear(void) { Ink_Clear(); }

void sim_set_ink(const uint8_t src[512]) { memcpy((void *)Ink_Raw(), src, 512); }

void sim_get_ink(uint8_t dst[512]) { memcpy(dst, (const void *)Ink_Raw(), 512); }

void sim_draw_rect(int16_t x0, int16_t y0, int16_t x1, int16_t y1) {
    Ink_Rect(x0, y0, x1, y1);
}

uint8_t sim_predict_cnn(uint8_t out_16x16[256], int32_t scores[10]) {
    Img_BBox bbox;
    uint8_t bmp16[64];
    if (!Img_FindBBox(&bbox)) {
        memset(out_16x16, 0, 256);
        memset(scores, 0, 40);
        return 255;
    }
    Img_Resample16x16_2bit(bmp16, &bbox, 4u, 1u);
    uint8_t best = CNN_Scores(bmp16, &bbox, scores);
    for (uint8_t gy = 0u; gy < 16u; gy++) {
        for (uint8_t gx = 0u; gx < 16u; gx++) {
            out_16x16[(uint16_t)gy * 16u + gx] =
                (uint8_t)((bmp16[(uint8_t)((gy << 2) | (gx >> 2))] >> ((gx & 3u) << 1)) & 3u);
        }
    }
    return best;
}

uint8_t sim_predict_mlp(uint8_t out_8x8[64], int32_t scores_out[10]) {
    Img_BBox bbox;
    uint8_t img[64], best_img[64];
    uint8_t side, prev_side = 0, best_mode = 0, best_digit = 0, digit = 0, best_side = 0;
    int32_t scores[10], fused[10], best_gap = 0;
    static const uint8_t M[3] = {4u, 3u, 2u};
    if (!Img_FindBBox(&bbox)) {
        memset(out_8x8, 0, 64);
        memset(scores_out, 0, 40);
        return 255;
    }
    for (uint8_t c = 0; c < 10; c++) fused[c] = 0;
    for (uint8_t mode = 0; mode < 3; mode++) {
        side = Img_CalcSide(&bbox, M[mode]);
        if (mode == 0u || side != prev_side) {
            Img_ResampleExactBBox(img, &bbox, M[mode]);
            Img_SmoothGain5Tap(img);
            for (uint8_t i = 0; i < 32; i++) {
                uint8_t t = img[i]; img[i] = img[63 - i]; img[63 - i] = t;
            }
            digit = MLP_Scores(img, scores);
            prev_side = side;
        }
        uint8_t sec = (digit == 0) ? 1 : 0;
        for (uint8_t i = 0; i < 10; i++) if (i != digit && scores[i] > scores[sec]) sec = i;
        int32_t gap = scores[digit] - scores[sec];
        if (mode == 0u || gap > best_gap) {
            best_gap = gap; best_mode = mode; best_side = side;
            memcpy(best_img, img, 64);
        }
        int32_t w = gap >> 6;
        if (w < 1) w = 1; else if (w > 255) w = 255;
        for (uint8_t c = 0; c < 10; c++) fused[c] += scores[c] * w;
    }
    for (uint8_t c = 1; c < 10; c++) if (fused[c] > fused[best_digit]) best_digit = c;
    memcpy(out_8x8, best_img, 64);
    memcpy(scores_out, fused, 40);
    (void)best_mode; (void)best_side;
    return best_digit;
}
''')
        so_path = td / "libdigit_sim.so"
        subprocess.run(
            [
                "cc", "-O2", "-shared", "-fPIC",
                f"-I{FW_DIR}",
                str(bridge_c),
                str(FW_DIR / "ink_map.c"),
                str(FW_DIR / "img_prep.c"),
                str(FW_DIR / "cnn_run.c"),
                str(FW_DIR / "mlp_run.c"),
                "-o", str(so_path),
            ],
            check=True,
        )
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.sim_set_ink.argtypes = [ctypes.c_void_p]
        self.lib.sim_get_ink.argtypes = [ctypes.c_void_p]
        self.lib.sim_draw_rect.argtypes = [ctypes.c_int16, ctypes.c_int16, ctypes.c_int16, ctypes.c_int16]
        self.lib.sim_predict_cnn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.sim_predict_cnn.restype = ctypes.c_uint8
        self.lib.sim_predict_mlp.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.sim_predict_mlp.restype = ctypes.c_uint8

    def clear(self):
        self.lib.sim_clear()

    def load_ink(self, raw_512: bytes):
        buf = (ctypes.c_uint8 * 512).from_buffer_copy(raw_512)
        self.lib.sim_set_ink(buf)

    def get_ink_grid(self) -> np.ndarray:
        buf = (ctypes.c_uint8 * 512)()
        self.lib.sim_get_ink(buf)
        arr = np.frombuffer(bytes(buf), dtype=np.uint8).reshape(64, 8)
        return np.rot90(np.unpackbits(arr, bitorder="little", axis=1), 2)

    def draw_segment(self, x0: int, y0: int, x1: int, y1: int, radius: int = 2):
        """Mirror main.c Bresenham interpolation + 180-deg hardware LCD mapping into Ink_Rect."""
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * s / steps))
            y = int(round(y0 + (y1 - y0) * s / steps))
            # Physical LCD is mounted 180 deg relative to bitmap coordinates
            lx = (LCD_W - 1) - x
            ly = (LCD_H - 1) - y
            self.lib.sim_draw_rect(lx - radius, ly - radius, lx + radius, ly + radius)

    def predict_cnn(self):
        out16 = (ctypes.c_uint8 * 256)()
        sc = (ctypes.c_int32 * 10)()
        pred = int(self.lib.sim_predict_cnn(out16, sc))
        if pred == 255:
            return None, np.zeros((16, 16), dtype=np.uint8), [0] * 10
        return pred, np.ctypeslib.as_array(out16).reshape(16, 16).copy(), [int(sc[i]) for i in range(10)]

    def predict_mlp(self):
        out8 = (ctypes.c_uint8 * 64)()
        sc = (ctypes.c_int32 * 10)()
        pred = int(self.lib.sim_predict_mlp(out8, sc))
        if pred == 255:
            return None, np.zeros((8, 8), dtype=np.uint8), [0] * 10
        return pred, np.ctypeslib.as_array(out8).reshape(8, 8).copy(), [int(sc[i]) for i in range(10)]

    def close(self):
        self._tmp.cleanup()


class DigitLCDHardwareRigApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PIC18F4520 實體觸控 LCD 本機模擬面板 (ILI9341 + 七段 + RB1/RB2)")
        self.root.configure(bg="#111613")
        self.sim = NativeDigitLCDSim()
        self.samples = self._load_samples()
        self.sample_idx = -1
        self._last_pt = None
        self._auto_job = None

        self.model_var = tk.StringVar(value="cnn")
        self.auto_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="就緒 — 請在左側 2.4\" TFT 觸控畫布手寫數字 0–9")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _load_samples():
        if not DATA_PATH.exists():
            return []
        return [json.loads(l) for l in DATA_PATH.read_text().splitlines() if l.strip()]

    def _build_ui(self):
        main = tk.Frame(self.root, bg="#111613", padx=12, pady=12)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: 2.4" ILI9341 240x320 Touch LCD
        lcd_box = tk.LabelFrame(
            main, text=" 2.4\" ILI9341 TFT + XPT2046 觸控畫布 (240×320, 黑底白筆) ",
            bg="#18221d", fg="#9bd6b4", font=("Menlo", 10, "bold"), padx=8, pady=8,
        )
        lcd_box.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        self.canvas = tk.Canvas(
            lcd_box, width=CANVAS_W, height=CANVAS_H, bg="#000000",
            highlightthickness=2, highlightbackground="#36483e", cursor="crosshair",
        )
        self.canvas.pack()
        # Visual 240x240 square-region guide inside 240x320 TFT
        self.canvas.create_rectangle(
            1, 1, CANVAS_W - 2, CANVAS_H - 2, outline="#1f3027", dash=(4, 4),
        )
        self.canvas.bind("<ButtonPress-1>", self._on_down)
        self.canvas.bind("<B1-Motion>", self._on_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)

        # Sample loader bar under TFT
        s_bar = tk.Frame(lcd_box, bg="#18221d", pady=6)
        s_bar.pack(fill=tk.X)
        tk.Button(s_bar, text="◀ 上一筆實機樣本", command=lambda: self._step_sample(-1),
                  bg="#24332b", fg="#dce8e0", relief=tk.FLAT, padx=8).pack(side=tk.LEFT)
        self.sample_lbl = tk.Label(s_bar, text=f"實機樣本: - / {len(self.samples)}",
                                   bg="#18221d", fg="#9bd6b4", font=("Menlo", 9))
        self.sample_lbl.pack(side=tk.LEFT, expand=True)
        tk.Button(s_bar, text="下一筆實機樣本 ▶", command=lambda: self._step_sample(1),
                  bg="#24332b", fg="#dce8e0", relief=tk.FLAT, padx=8).pack(side=tk.RIGHT)

        # Right: Hardware rig (7-Seg + RB1/RB2 + Model preview + Log)
        right = tk.Frame(main, bg="#111613")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Top row: 7-Segment + Tactile Buttons
        rig_box = tk.LabelFrame(
            right, text=" 硬體輸出與實體按鈕 (共陽極七段 RD4..7/RB3..5 + RB2/RB1) ",
            bg="#18221d", fg="#9bd6b4", font=("Menlo", 10, "bold"), padx=10, pady=8,
        )
        rig_box.pack(fill=tk.X, pady=(0, 8))

        rig_row = tk.Frame(rig_box, bg="#18221d")
        rig_row.pack(fill=tk.X)
        self.seg7 = SevenSegCanvas(rig_row)
        self.seg7.pack(side=tk.LEFT, padx=(4, 16))
        self.btn_predict = TactileButton(rig_row, "PREDICT (RB2)", "#d9382e", "#9e231c", self.on_predict)
        self.btn_predict.pack(side=tk.LEFT, padx=8)
        self.btn_clear = TactileButton(rig_row, "CLEAR (RB1)", "#2c3138", "#16191d", self.on_clear)
        self.btn_clear.pack(side=tk.LEFT, padx=8)

        # Model switch + options
        opt_box = tk.LabelFrame(
            right, text=" 韌體模型切換 (對應 main.c #define USE_CNN_16X16) ",
            bg="#18221d", fg="#9bd6b4", font=("Menlo", 10, "bold"), padx=10, pady=6,
        )
        opt_box.pack(fill=tk.X, pady=(0, 8))
        tk.Radiobutton(
            opt_box, text="16×16 2L-CNN (digit_model.h · 100% N=50)",
            variable=self.model_var, value="cnn", command=self.on_predict,
            bg="#18221d", fg="#e6f2eb", selectcolor="#25352d", activebackground="#18221d",
        ).pack(anchor="w")
        tk.Radiobutton(
            opt_box, text="8×8 Exact MLP (weights.h · 88% N=50)",
            variable=self.model_var, value="mlp", command=self.on_predict,
            bg="#18221d", fg="#e6f2eb", selectcolor="#25352d", activebackground="#18221d",
        ).pack(anchor="w")
        tk.Checkbutton(
            opt_box, text="抬筆 180ms 自動辨識（取消勾選 = 純按 RB2 實體按鈕）",
            variable=self.auto_var, bg="#18221d", fg="#9bd6b4",
            selectcolor="#25352d", activebackground="#18221d",
        ).pack(anchor="w", pady=(2, 0))

        # Middle row: Model input preview + 0..9 confidence bars
        mid = tk.Frame(right, bg="#111613")
        mid.pack(fill=tk.X, pady=(0, 8))

        prev_box = tk.LabelFrame(
            mid, text=" PIC18 實視輸入預覽 ", bg="#18221d", fg="#9bd6b4",
            font=("Menlo", 9, "bold"), padx=8, pady=6,
        )
        prev_box.pack(side=tk.LEFT, padx=(0, 8))
        self.prev_canvas = tk.Canvas(prev_box, width=160, height=160, bg="#080c0a", highlightthickness=0)
        self.prev_canvas.pack()

        bar_box = tk.LabelFrame(
            mid, text=" 0–9 類別分數分布 ", bg="#18221d", fg="#9bd6b4",
            font=("Menlo", 9, "bold"), padx=8, pady=6,
        )
        bar_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.bar_canvas = tk.Canvas(bar_box, width=220, height=160, bg="#080c0a", highlightthickness=0)
        self.bar_canvas.pack(fill=tk.BOTH, expand=True)

        # UART Console
        log_box = tk.LabelFrame(
            right, text=" UART Console (9600 bps 輸出預覽) ", bg="#18221d", fg="#9bd6b4",
            font=("Menlo", 9, "bold"), padx=6, pady=6,
        )
        log_box.pack(fill=tk.BOTH, expand=True)
        self.log_txt = tk.Text(log_box, height=8, width=48, bg="#060908", fg="#78f0a8",
                               font=("Menlo", 9), relief=tk.FLAT)
        self.log_txt.pack(fill=tk.BOTH, expand=True)

        tk.Label(self.root, textvariable=self.status_var, bg="#0c100e", fg="#b8d0c2",
                 font=("Menlo", 9), anchor="w", padx=12, pady=4).pack(fill=tk.X)

    def _to_lcd(self, cx: int, cy: int):
        lx = max(0, min(LCD_W - 1, int(round(cx / DISP_SCALE))))
        ly = max(0, min(LCD_H - 1, int(round(cy / DISP_SCALE))))
        return lx, ly

    def _on_down(self, e):
        if self._auto_job is not None:
            self.root.after_cancel(self._auto_job)
            self._auto_job = None
        lx, ly = self._to_lcd(e.x, e.y)
        self._last_pt = (lx, ly, e.x, e.y)
        self.sim.draw_segment(lx, ly, lx, ly, radius=2)
        r = int(2 * DISP_SCALE)
        self.canvas.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill="#ffffff", outline="")

    def _on_move(self, e):
        if self._last_pt is None:
            return
        lx0, ly0, cx0, cy0 = self._last_pt
        lx1, ly1 = self._to_lcd(e.x, e.y)
        self.sim.draw_segment(lx0, ly0, lx1, ly1, radius=2)
        self.canvas.create_line(cx0, cy0, e.x, e.y, fill="#ffffff", width=max(3, int(4 * DISP_SCALE)),
                                capstyle=tk.ROUND, smooth=True)
        self._last_pt = (lx1, ly1, e.x, e.y)

    def _on_up(self, _e):
        self._last_pt = None
        if self.auto_var.get():
            self._auto_job = self.root.after(180, self.on_predict)

    def _step_sample(self, delta: int):
        if not self.samples:
            return
        self.sample_idx = (self.sample_idx + delta) % len(self.samples)
        row = self.samples[self.sample_idx]
        self.sim.load_ink(bytes.fromhex(row["bitmap_hex"]))
        self.sample_lbl.config(text=f"實機樣本: #{self.sample_idx + 1}/{len(self.samples)} (真值={row['label']})")
        # Render 64x64 ink upright onto 240x320 TFT canvas (horizontal pad=40 LCD px = 60 canvas px)
        grid = self.sim.get_ink_grid()
        self.canvas.delete("all")
        self.canvas.create_rectangle(1, 1, CANVAS_W - 2, CANVAS_H - 2, outline="#1f3027", dash=(4, 4))
        cell = 5.0 * DISP_SCALE  # 7.5 px per 64x64 bitmap cell
        ys, xs = np.where(grid > 0)
        for y, x in zip(ys, xs):
            cx0 = (x * 5 - 40) * DISP_SCALE
            cy0 = (y * 5) * DISP_SCALE
            self.canvas.create_rectangle(cx0, cy0, cx0 + cell, cy0 + cell, fill="#ffffff", outline="")
        self.on_predict(true_label=int(row["label"]))

    def on_clear(self):
        if self._auto_job is not None:
            self.root.after_cancel(self._auto_job)
            self._auto_job = None
        self.sim.clear()
        self.canvas.delete("all")
        self.canvas.create_rectangle(1, 1, CANVAS_W - 2, CANVAS_H - 2, outline="#1f3027", dash=(4, 4))
        self.prev_canvas.delete("all")
        self.bar_canvas.delete("all")
        self.seg7.set_char("-")
        self.sample_lbl.config(text=f"實機樣本: - / {len(self.samples)}")
        self.status_var.set("已清除 LCD 畫布、ink[512] 與七段顯示器")
        self._append_log("Clearing...\nReady\n")

    def on_predict(self, true_label=None):
        self._auto_job = None
        t0 = time.perf_counter()
        mode = self.model_var.get()
        if mode == "cnn":
            pred, img_grid, scores = self.sim.predict_cnn()
            tag = "16×16 2L-CNN"
        else:
            pred, img_grid, scores = self.sim.predict_mlp()
            tag = "8×8 Exact MLP"
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if pred is None:
            self.seg7.set_char("-")
            self.prev_canvas.delete("all")
            self.bar_canvas.delete("all")
            self.status_var.set("Canvas Empty — 請先在左側畫布寫數字")
            self._append_log("Canvas Empty\n")
            return

        self.seg7.set_char(str(pred))
        self._render_preview(img_grid, max_v=3 if mode == "cnn" else 16)
        self._render_bars(scores, pred)
        truth_s = f" | 真值={true_label} ({'HIT' if pred == true_label else 'MISS'})" if true_label is not None else ""
        self.status_var.set(f"[{tag}] 預測 = {pred}{truth_s} | 推論耗時 = {dt_ms:.2f} ms")
        self._append_log(f"[{tag}] Prediction = {pred}{truth_s} ({dt_ms:.2f} ms)\n")

    def _render_preview(self, grid: np.ndarray, max_v: int):
        self.prev_canvas.delete("all")
        n = grid.shape[0]
        cell = 160.0 / n
        for y in range(n):
            for x in range(n):
                v = int(grid[y, x])
                if v <= 0:
                    continue
                g = int(round(255 * min(1.0, v / float(max_v))))
                col = f"#{g:02x}{g:02x}{g:02x}"
                self.prev_canvas.create_rectangle(x * cell, y * cell, (x + 1) * cell, (y + 1) * cell,
                                                  fill=col, outline="")

    def _render_bars(self, scores: list, best: int):
        self.bar_canvas.delete("all")
        mn, mx = min(scores), max(scores)
        span = max(1, mx - mn)
        for d in range(10):
            y = 8 + d * 15
            frac = (scores[d] - mn) / float(span)
            w = int(round(frac * 150))
            col = "#4cd98c" if d == best else "#3a5a4a"
            self.bar_canvas.create_text(12, y + 5, text=str(d), fill="#dce8e0", font=("Menlo", 9, "bold"))
            self.bar_canvas.create_rectangle(26, y, 26 + max(2, w), y + 10, fill=col, outline="")
            self.bar_canvas.create_text(184, y + 5, text=str(scores[d]), fill="#9bd6b4",
                                        font=("Menlo", 8), anchor="w")

    def _append_log(self, msg: str):
        self.log_txt.insert(tk.END, msg)
        self.log_txt.see(tk.END)

    def _on_close(self):
        self.sim.close()
        self.root.destroy()


def run_self_test():
    sim = NativeDigitLCDSim()
    try:
        rows = [json.loads(l) for l in DATA_PATH.read_text().splitlines() if l.strip()]
        cnn_ok = mlp_ok = 0
        for row in rows:
            sim.load_ink(bytes.fromhex(row["bitmap_hex"]))
            p_cnn, bmp16, sc_cnn = sim.predict_cnn()
            p_mlp, bmp8, sc_mlp = sim.predict_mlp()
            assert bmp16.shape == (16, 16) and bmp8.shape == (8, 8)
            assert len(sc_cnn) == 10 and len(sc_mlp) == 10
            if p_cnn == int(row["label"]):
                cnn_ok += 1
            if p_mlp == int(row["label"]):
                mlp_ok += 1
        assert cnn_ok == 50, f"Expected 50/50 CNN, got {cnn_ok}"
        assert mlp_ok == 44, f"Expected 44/50 MLP, got {mlp_ok}"

        # Synthetic touch drawing test (digit '7' drawn upright on 240x320 LCD)
        sim.clear()
        sim.draw_segment(70, 60, 170, 60, radius=2)
        sim.draw_segment(170, 60, 100, 250, radius=2)
        p_draw, img16, _ = sim.predict_cnn()
        assert p_draw == 7 and int(img16.max()) > 0, f"Stroke draw check failed: pred={p_draw}"
        print(f"PASS digit_lcd_sim --self-test (CNN={cnn_ok}/50, MLP={mlp_ok}/50, touch-draw '7'->{p_draw})")
    finally:
        sim.close()


def main():
    ap = argparse.ArgumentParser(description="PIC18F4520 Physical Touch LCD Local Hardware Simulator")
    ap.add_argument("--self-test", action="store_true", help="Run headless verification without GUI")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        root = tk.Tk()
        DigitLCDHardwareRigApp(root)
        root.mainloop()


if __name__ == "__main__":
    main()
