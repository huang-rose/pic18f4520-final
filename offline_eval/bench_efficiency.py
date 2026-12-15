"""Measure exact PIC18F4520 hardware operation counts and estimated instruction cycles
across all stages on the 50 real PIC samples (dataset/handwritten_data.jsonl):

  Stage 0: Baseline LCD-Integration (ff1edf1)
  Stage 1: Initial Exact+Smooth+Fusion (16e6b8c)
  Pass 1 : + Byte-skip BBox, {4,3,2} rebuild avoidance, duplicate-side skip
  Pass 2 : + Division-free 5-bit uint16 resampler, byte-wise row skip, row_ox*oy
  Pass 3 : + 8x8 hardware-multiply sparse INT16/32 MLP (final)

Also benchmarks actual compiled host C wall-clock latency (libpic_ref vs libfw_port).
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np

from benchmark_suite import load_real_dataset
from pic_sim import DEFAULT_WEIGHTS, mlp_scores, pack_bitmap_bytes, predict_multiscale
from verify_firmware_port import MARGIN_NUM32, _CFwPortResult, py_predict_exact_smooth

# Conservative PIC18F4520 XC8 instruction-cycle weights (8 MHz Fosc = 2 MIPS, 0.5 us/cycle):
# - Ink_Get(x, y) call + bounds + shift + return: ~30 cycles
# - Direct byte check (row[bx] == 0): ~8 cycles
# - Active bit step in byte loop: ~10 cycles
# - 32-bit unsigned division (uint32 / uint32 software loop): ~420 cycles
# - 16-bit unsigned division (uint16 / uint16 software loop): ~180 cycles
# - 5-bit uint16 restoring division (5 iter shifts + compares): ~55 cycles
# - 32x32 signed software multiply ___lmul + 32-bit add: ~185 cycles
# - 8x8->16 hardware MULWF + 16-bit add: ~22 cycles
# - 8x8->16 hardware MULWF + 32-bit add: ~32 cycles
# - Resampler inner pixel check (baseline/stage1): ~35 cycles (incl Ink_Get)
# - 5-tap 8x8 smooth filter (64 uint8 ops): ~1,400 cycles
CYCLES = {
    "ink_get": 30,
    "byte_check": 8,
    "bit_step": 10,
    "div32": 420,
    "div16": 180,
    "div5bit": 55,
    "mul32_mac": 185,
    "mul8_add16": 22,
    "mul8_add32": 32,
    "row_mul8": 20,
    "smooth5tap": 1400,
    "fusion_op": 60,  # int32 * uint8 + int32 add (30 ops)
}


@dataclass
class OpCounts:
    name: str
    ink_gets: float = 0.0
    byte_checks: float = 0.0
    bit_steps: float = 0.0
    div32: float = 0.0
    div16: float = 0.0
    div5bit: float = 0.0
    mul32_macs: float = 0.0
    mul8_l1_macs: float = 0.0
    mul8_l2_macs: float = 0.0
    row_muls: float = 0.0
    smooth_calls: float = 0.0
    fusion_ops: float = 0.0

    def est_cycles(self) -> float:
        return (
            self.ink_gets * CYCLES["ink_get"]
            + self.byte_checks * CYCLES["byte_check"]
            + self.bit_steps * CYCLES["bit_step"]
            + self.div32 * CYCLES["div32"]
            + self.div16 * CYCLES["div16"]
            + self.div5bit * CYCLES["div5bit"]
            + self.mul32_macs * CYCLES["mul32_mac"]
            + self.mul8_l1_macs * CYCLES["mul8_add16"]
            + self.mul8_l2_macs * CYCLES["mul8_add32"]
            + self.row_muls * CYCLES["row_mul8"]
            + self.smooth_calls * CYCLES["smooth5tap"]
            + self.fusion_ops * CYCLES["fusion_op"]
        )


def count_resample_stage1(grid: np.ndarray, xmin: int, xmax: int, ymin: int, ymax: int, num32: int):
    w, h = xmax - xmin + 1, ymax - ymin + 1
    span = max(w, h)
    margin = 0 if num32 == 0 else (span * num32 + 31) >> 5
    side = span + 2 * margin
    l8 = 4 * (xmin + xmax + 1) - 4 * side
    t8 = 4 * (ymin + ymax + 1) - 4 * side
    ink_gets = 0
    row_muls = 0
    for gy in range(8):
        y0, y1 = t8 + gy * side, t8 + (gy + 1) * side
        sy0 = 0 if y0 <= 0 else (y0 >> 3)
        sy1 = -1 if y1 <= 0 else min(63, (y1 - 1) >> 3)
        for gx in range(8):
            x0, x1 = l8 + gx * side, l8 + (gx + 1) * side
            sx0 = 0 if x0 <= 0 else (x0 >> 3)
            sx1 = -1 if x1 <= 0 else min(63, (x1 - 1) >> 3)
            if sy0 <= sy1 and sx0 <= sx1:
                ink_gets += (sy1 - sy0 + 1) * (sx1 - sx0 + 1)
                row_muls += int(grid[sy0 : sy1 + 1, sx0 : sx1 + 1].sum())
    return side, ink_gets, row_muls, 64


def count_resample_pass2(grid: np.ndarray, raw_bytes: np.ndarray, xmin: int, xmax: int, ymin: int, ymax: int, num32: int):
    w, h = xmax - xmin + 1, ymax - ymin + 1
    span = max(w, h)
    margin = 0 if num32 == 0 else (span * num32 + 31) >> 5
    side = span + 2 * margin
    l8 = 4 * (xmin + xmax + 1) - 4 * side
    t8 = 4 * (ymin + ymax + 1) - 4 * side
    byte_checks = 0
    bit_steps = 0
    row_muls = 0
    div5 = 0
    for gy in range(8):
        y0, y1 = t8 + gy * side, t8 + (gy + 1) * side
        sy0 = 0 if y0 <= 0 else (y0 >> 3)
        sy1 = -1 if y1 <= 0 else min(63, (y1 - 1) >> 3)
        if sy0 > sy1:
            continue
        for gx in range(8):
            x0, x1 = l8 + gx * side, l8 + (gx + 1) * side
            sx0 = 0 if x0 <= 0 else (x0 >> 3)
            sx1 = -1 if x1 <= 0 else min(63, (x1 - 1) >> 3)
            if sx0 > sx1:
                continue
            bx0, bx1 = sx0 >> 3, sx1 >> 3
            cell_nonzero = False
            for sy in range(sy0, sy1 + 1):
                row_nonzero = False
                for bx in range(bx0, bx1 + 1):
                    byte_checks += 1
                    b = int(raw_bytes[sy * 8 + bx])
                    if b == 0:
                        continue
                    x0_b = bx << 3
                    lo = max(x0_b, sx0)
                    hi = min(x0_b + 7, sx1)
                    b >>= lo & 7
                    sx = lo
                    while sx <= hi and b != 0:
                        bit_steps += 1
                        if b & 1:
                            row_nonzero = True
                        b >>= 1
                        sx += 1
                if row_nonzero:
                    row_muls += 1
                    cell_nonzero = True
            if cell_nonzero:
                div5 += 1
    return side, byte_checks, bit_steps, row_muls, div5


def main() -> None:
    real = load_real_dataset()
    W1 = DEFAULT_WEIGHTS.w1.astype(np.int32)
    B1 = DEFAULT_WEIGHTS.b1.astype(np.int32)
    N = len(real)

    s0 = OpCounts("Baseline (ff1edf1)")
    s1 = OpCounts("Pre-Opt (16e6b8c)")
    p1 = OpCounts("Pass 1 (BBox+Dedup+Order)")
    p2 = OpCounts("Pass 2 (+NoDiv ByteResamp)")
    p3 = OpCounts("Pass 3 (+Sparse 8x8 MLP)")

    for lbl, g, rec in real:
        raw_bytes = np.frombuffer(pack_bitmap_bytes(g), dtype=np.uint8)
        ys, xs = np.nonzero(g)
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        span = max(xmax - xmin + 1, ymax - ymin + 1)

        # --- Stage 0: Baseline ff1edf1 (4 scans, 4 resamples with div16, 3 dense 32-bit MLPs) ---
        s0.ink_gets += 4 * 4096
        for div in (8, 16, 0, (8, 16, 0)[rec["selected_mode"]]):
            m = 0 if div == 0 else (span + div - 1) // div
            cell = (span + 2 * m + 7) // 8
            s0.ink_gets += 64 * cell * cell
            s0.div16 += 64
        s0.mul32_macs += 3 * (16 * 64 + 10 * 16)

        # --- Stage 1: 16e6b8c (1 naive 4096 scan, 3 scales + rebuild if best_mode!=2, 3 dense 32-bit MLPs) ---
        ok, bm_432, bd, md, mg, ms, mi = py_predict_exact_smooth(g)
        # In 16e6b8c order was (2,3,4), so best_mode==2 corresponds to num32==4 (index 0 in (4,3,2))
        gaps_234 = [mg[2], mg[1], mg[0]]
        bm_234 = int(np.argmax(gaps_234))
        s1.ink_gets += 4096
        s1.fusion_ops += 30
        modes_s1 = [2, 3, 4] + ([] if bm_234 == 2 else [[2, 3, 4][bm_234]])
        for num32 in modes_s1:
            _, ig, rm, d32 = count_resample_stage1(g, xmin, xmax, ymin, ymax, num32)
            s1.ink_gets += ig
            s1.row_muls += rm
            s1.div32 += d32
            s1.smooth_calls += 1
        s1.mul32_macs += 3 * (16 * 64 + 10 * 16)

        # --- Pass 1: byte-skip BBox, {4,3,2} order, dedup same-side scales, best_side!=prev_side ---
        # BBox byte-skip
        bb_bytes = 512
        bb_bits = 0
        for b in raw_bytes:
            if b != 0:
                v = int(b)
                while v:
                    bb_bits += 1
                    v >>= 1
        for st in (p1, p2, p3):
            st.byte_checks += bb_bytes
            st.bit_steps += bb_bits
            st.fusion_ops += 30

        prev_side = -1
        best_side = -1
        best_gap = -1
        best_num32 = 4
        unique_modes_idx = []
        for idx_m, num32 in enumerate((4, 3, 2)):
            side = span + 2 * ((span * num32 + 31) >> 5)
            if idx_m == 0 or side != prev_side:
                unique_modes_idx.append((idx_m, num32))
                prev_side = side
            if idx_m == 0 or mg[idx_m] > best_gap:
                best_gap = mg[idx_m]
                best_side = side
                best_num32 = num32

        rebuild_nums = [] if best_side == prev_side else [best_num32]

        # Pass 1 counts (still old resampler + dense 32-bit MLP, but fewer runs!)
        for _, num32 in unique_modes_idx:
            _, ig, rm, d32 = count_resample_stage1(g, xmin, xmax, ymin, ymax, num32)
            p1.ink_gets += ig
            p1.row_muls += rm
            p1.div32 += d32
            p1.smooth_calls += 1
            p1.mul32_macs += 16 * 64 + 10 * 16
        for num32 in rebuild_nums:
            _, ig, rm, d32 = count_resample_stage1(g, xmin, xmax, ymin, ymax, num32)
            p1.ink_gets += ig
            p1.row_muls += rm
            p1.div32 += d32
            p1.smooth_calls += 1

        # Pass 2 counts (new division-free byte-wise resampler + dense 32-bit MLP)
        for _, num32 in unique_modes_idx:
            _, bc, bs, rm, d5 = count_resample_pass2(g, raw_bytes, xmin, xmax, ymin, ymax, num32)
            p2.byte_checks += bc
            p2.bit_steps += bs
            p2.row_muls += rm
            p2.div5bit += d5
            p2.smooth_calls += 1
            p2.mul32_macs += 16 * 64 + 10 * 16
        for num32 in rebuild_nums:
            _, bc, bs, rm, d5 = count_resample_pass2(g, raw_bytes, xmin, xmax, ymin, ymax, num32)
            p2.byte_checks += bc
            p2.bit_steps += bs
            p2.row_muls += rm
            p2.div5bit += d5
            p2.smooth_calls += 1

        # Pass 3 counts (Pass 2 resampler + sparse 8x8 hardware-multiply MLP!)
        for idx_m, num32 in unique_modes_idx:
            _, bc, bs, rm, d5 = count_resample_pass2(g, raw_bytes, xmin, xmax, ymin, ymax, num32)
            p3.byte_checks += bc
            p3.bit_steps += bs
            p3.row_muls += rm
            p3.div5bit += d5
            p3.smooth_calls += 1
            x = mi[idx_m].astype(np.int32)
            nz_in = int((x > 0).sum())
            z1 = B1 * 16 + W1 @ x
            h_act = int(((np.minimum(127, np.maximum(0, z1) >> 7)) > 0).sum())
            p3.mul8_l1_macs += 16 * nz_in
            p3.mul8_l2_macs += 10 * h_act
        for num32 in rebuild_nums:
            _, bc, bs, rm, d5 = count_resample_pass2(g, raw_bytes, xmin, xmax, ymin, ymax, num32)
            p3.byte_checks += bc
            p3.bit_steps += bs
            p3.row_muls += rm
            p3.div5bit += d5
            p3.smooth_calls += 1

    print("=== Average PIC18F4520 Operation Counts & Estimated Time per Prediction (Real N=50, 2 MIPS) ===")
    base_cyc = s1.est_cycles() / N
    ff_cyc = s0.est_cycles() / N
    for st in (s0, s1, p1, p2, p3):
        cyc = st.est_cycles() / N
        ms = cyc / 2000.0  # 2,000 instruction cycles per ms at 8 MHz (2 MIPS)
        sp_s1 = base_cyc / cyc
        sp_ff = ff_cyc / cyc
        print(
            f"{st.name:28s} | InkGet={st.ink_gets/N:7.0f} | Div32={st.div32/N:5.0f} | "
            f"Mul32={st.mul32_macs/N:5.0f} | Mul8={((st.mul8_l1_macs+st.mul8_l2_macs)/N):5.0f} | "
            f"Est={cyc:8.0f} cyc (~{ms:5.1f} ms) | {sp_s1:4.2f}x vs 16e6b8c | {sp_ff:4.2f}x vs ff1edf1"
        )

    # Host C timing benchmark (1,000 full 50-sample passes = 50,000 predictions)
    lib_ref = ctypes.CDLL("./libpic_ref.dylib")
    lib_fw = ctypes.CDLL("./libfw_port.dylib")
    lib_fw.fw_set_ink_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib_fw.fw_predict.argtypes = [ctypes.POINTER(_CFwPortResult)]

    bufs = [np.frombuffer(pack_bitmap_bytes(g), dtype=np.uint8).copy() for _, g, _ in real]
    res = _CFwPortResult()
    t0 = time.perf_counter()
    for _ in range(400):
        for b in bufs:
            lib_fw.fw_set_ink_bytes(b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            lib_fw.fw_predict(ctypes.byref(res))
    dt_fw = (time.perf_counter() - t0) / (400 * N) * 1e6
    print(f"\nHost arm64 C throughput (Pass 3 libfw_port): {dt_fw:.2f} us/prediction ({1e6/dt_fw:,.0f} pred/sec)")


if __name__ == "__main__":
    main()
