"""End-to-end verification of real-time optimized calc_main.c (2L CNN + incremental cache + XPT2046)."""
import struct
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "pc_client"))
sys.path.insert(0, str(ROOT_DIR / "training"))

from train_calc_model import generate_symbol_strokes
from calc_uart import LocalPIC18Sim, pack_strokes_packet, format_fixed_x100, render_oled_bitmap


def synthesize_expression_canvas(expr_str, rng):
    strokes_canvas = []
    n = len(expr_str)
    slot_w = min(76.0, 580.0 / max(1, n))
    x_cursor = 24.0
    for ch in expr_str:
        sts = generate_symbol_strokes(ch, rng)
        ch_w = slot_w * (0.68 if ch not in (".", "1") else 0.42)
        ch_h = 110.0
        y0 = 115.0 + rng.uniform(-8.0, 8.0)
        for st in sts:
            pts = []
            for px, py in st:
                cx = x_cursor + px * ch_w + rng.normal(0, 1.0)
                cy = y0 + py * ch_h + rng.normal(0, 1.0)
                pts.append((max(0, min(639, cx)), max(0, min(351, cy))))
            strokes_canvas.append(pts)
        x_cursor += slot_w * 0.96
    return strokes_canvas


def main():
    sim = LocalPIC18Sim()
    try:
        assert sim.ping() == b"C"

        rng = np.random.default_rng(123)
        cases = [
            ("12+34=",    0, 4600),
            ("(8+2)*5=",  0, 5000),
            ("25-8/2",    0, 2100),
            ("-5+12.5",   0, 750),
            ("9/0",       2, 0),
            ("7*(3+4)-1", 0, 4800),
        ]
        passed = 0
        for expr, exp_st, exp_val in cases:
            sim.clear()
            sts = synthesize_expression_canvas(expr, rng)
            pkt, ns, np_tot = pack_strokes_packet(sts)
            raw = sim.eval_packet(pkt)
            assert raw[0:1] == b"A"
            nc = raw[1]
            rec = "".join(chr(raw[2 + i * 5]) for i in range(nc))
            st = raw[2 + nc * 5]
            val = struct.unpack("<i", raw[2 + nc * 5 + 1:2 + nc * 5 + 5])[0]
            ok = (rec == expr and st == exp_st and (exp_st != 0 or val == exp_val))
            if ok:
                passed += 1
            ans_str = format_fixed_x100(val) if st == 0 else ("DIV0" if st == 2 else "ERR")
            print(f"  Input: {expr:10s} -> PIC18 rec: {rec:10s} | ans={ans_str:6s} | {'PASS' if ok else 'DIFF'}")
        assert passed == len(cases), f"Only {passed}/{len(cases)} passed!"

        # Test incremental real-time cache (writing '12+34' stroke-by-stroke!)
        sim.clear()
        full_sts = synthesize_expression_canvas("12+34", rng)
        # First send all strokes except the last character's strokes
        pkt1, _, _ = pack_strokes_packet(full_sts[:-2])
        sim.eval_packet(pkt1)
        p1 = sim.profile()
        # Now append the final character '4' (2 strokes) -> ONLY 1 char should run CNN!
        pkt2, _, _ = pack_strokes_packet(full_sts)
        raw2 = sim.eval_packet(pkt2)
        p2 = sim.profile()
        nc2 = raw2[1]
        rec2 = "".join(chr(raw2[2 + i * 5]) for i in range(nc2))
        assert rec2 == "12+34" and p2[4] == 1 and p2[5] == 5, f"Incremental cache failed: rec={rec2}, prof={list(p2)}"
        print(f"  Incremental cache check: first eval CNN {p1[4]}/{p1[5]} -> after adding '4': CNN {p2[4]}/{p2[5]} (rec='{rec2}') PASS!")

        bmp_boot = render_oled_bitmap("boot")
        bmp_res = render_oled_bitmap("result", "12+34=", 0, 4600)
        bmp_div0 = render_oled_bitmap("result", "9/0", 2, 0)
        assert bmp_boot.shape == (64, 128) and bmp_boot.dtype == np.uint8 and int(bmp_boot.sum()) > 100
        assert bmp_res.shape == (64, 128) and int(bmp_res.sum()) > 100 and not np.array_equal(bmp_boot, bmp_res)
        assert bmp_div0.shape == (64, 128) and int(bmp_div0.sum()) > 50
        print(f"  Hardware OLED renderer check: boot={int(bmp_boot.sum())}px, res={int(bmp_res.sum())}px, div0={int(bmp_div0.sum())}px PASS!")
        print(f"PASS all {passed}/{len(cases)} expressions + incremental real-time cache + OLED renderer verification!")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
