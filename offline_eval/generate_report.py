"""Generate self-contained HTML visual report from live C/Python offline evaluation results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_suite import (
    build_synthetic_lcd_dataset,
    dilate_grid,
    fuse_scores,
    gray_post,
    load_real_dataset,
    resample_exact_int_fast,
)
from pic_sim import mlp_scores, predict_multiscale, rotate_180

OUT_HTML = Path(__file__).resolve().parent / "report.html"


def prep_opt1(grid_raw: np.ndarray, num32: int) -> np.ndarray:
    ys, xs = np.nonzero(grid_raw)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    span = max(xmax - xmin + 1, ymax - ymin + 1)
    margin = 0 if num32 == 0 else (span * num32 + 31) // 32
    side = span + 2 * margin
    l8 = 4 * (xmin + xmax + 1) - 4 * side
    t8 = 4 * (ymin + ymax + 1) - 4 * side
    raw = rotate_180(resample_exact_int_fast(grid_raw, l8, t8, side, side)).astype(np.int32).reshape(8, 8)
    p = np.pad(raw, 1, mode="constant")
    sm = (4 * p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2) >> 2
    return np.minimum(16, sm).astype(np.uint8).reshape(64)


def prep_opt2(grid_raw: np.ndarray, num32: int) -> np.ndarray:
    ys, xs = np.nonzero(grid_raw)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    span = max(xmax - xmin + 1, ymax - ymin + 1)
    margin = 0 if num32 == 0 else (span * num32 + 31) // 32
    side = span + 2 * margin
    l8 = 4 * (xmin + xmax + 1) - 4 * side
    t8 = 4 * (ymin + ymax + 1) - 4 * side
    g = dilate_grid(grid_raw, "cross1" if span > 20 else "none", span)
    raw = rotate_180(resample_exact_int_fast(g, l8, t8, side, side))
    return gray_post(raw, "smooth_cross_max")


def prep_exact_raw(grid_raw: np.ndarray, num32: int) -> np.ndarray:
    ys, xs = np.nonzero(grid_raw)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    span = max(xmax - xmin + 1, ymax - ymin + 1)
    margin = 0 if num32 == 0 else (span * num32 + 31) // 32
    side = span + 2 * margin
    l8 = 4 * (xmin + xmax + 1) - 4 * side
    t8 = 4 * (ymin + ymax + 1) - 4 * side
    return rotate_180(resample_exact_int_fast(grid_raw, l8, t8, side, side))


def eval_pair(real_data, synth_data, fn_real, fn_synth):
    r = sum(fn_real(g, rec) == lbl for lbl, g, rec in real_data)
    s = sum(fn_synth(g) == lbl for lbl, g in synth_data)
    return r, s


def render_svg_8x8(img64: list[int], size: int = 56) -> str:
    cell = size / 8.0
    rects = []
    for r in range(8):
        for c in range(8):
            v = img64[r * 8 + c]
            alpha = v / 16.0
            if alpha > 0:
                rects.append(
                    f'<rect x="{c*cell:.1f}" y="{r*cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                    f'fill="currentColor" fill-opacity="{alpha:.2f}"/>'
                )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" class="pxgrid">'
        f'<rect width="{size}" height="{size}" fill="var(--code-background)" rx="4"/>'
        + "".join(rects)
        + "</svg>"
    )


def build_cm_html(cm: np.ndarray, title: str, subtitle: str) -> str:
    rows = []
    header = "<tr><th></th>" + "".join(f"<th>{d}</th>" for d in range(10)) + "</tr>"
    for r in range(10):
        cells = [f"<th>{r}</th>"]
        for c in range(10):
            v = int(cm[r, c])
            if v == 0:
                cls = "cm-zero"
                txt = "·"
            elif r == c:
                cls = f"cm-ok cm-ok-{v}"
                txt = str(v)
            else:
                cls = "cm-err"
                txt = str(v)
            cells.append(f'<td class="{cls}">{txt}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"""
    <div class="box">
      <div class="box-title">{title}</div>
      <div class="box-sub">{subtitle}</div>
      <table class="cm">{header}{"".join(rows)}</table>
    </div>
    """


def main() -> None:
    real_data = load_real_dataset()
    synth_data = build_synthetic_lcd_dataset()

    # Compute exact metrics for comparison bars
    bars = []

    def add_bar(name: str, group: str, r_ok: int, s_ok: int):
        bars.append((name, group, r_ok / 50 * 100.0, s_ok / 450 * 100.0, r_ok, s_ok))

    # Baseline modes
    r_m0 = sum(rec["modes"][0]["prediction"] == lbl for lbl, _, rec in real_data)
    s_m0 = sum(predict_multiscale(g).mode_digits[0] == lbl for lbl, g in synth_data)
    add_bar("Baseline PIC (m=1/8)", "base", r_m0, s_m0)

    r_m2 = sum(rec["modes"][2]["prediction"] == lbl for lbl, _, rec in real_data)
    s_m2 = sum(predict_multiscale(g).mode_digits[2] == lbl for lbl, g in synth_data)
    add_bar("Baseline PIC (m=0)", "base", r_m2, s_m2)

    r_base = sum(rec["prediction"] == lbl for lbl, _, rec in real_data)
    s_base = sum(predict_multiscale(g).best_digit == lbl for lbl, g in synth_data)
    add_bar("Baseline PIC MaxGap", "base", r_base, s_base)

    # Pure Step 4 on Baseline (Weighted Score Sum [1,2,3])
    r_b_w = sum(
        fuse_scores(np.array([m["scores"] for m in rec["modes"]], dtype=np.int32), "score_weighted") == lbl
        for lbl, _, rec in real_data
    )
    s_b_w = sum(
        fuse_scores(predict_multiscale(g).mode_scores, "score_weighted") == lbl for lbl, g in synth_data
    )
    add_bar("Baseline + Weighted Score", "ms", r_b_w, s_b_w)

    # Step 3 Single-Scale ablations
    r_ex = sum(mlp_scores(prep_exact_raw(g, 2))[0] == lbl for lbl, g, _ in real_data)
    s_ex = sum(mlp_scores(prep_exact_raw(g, 2))[0] == lbl for lbl, g in synth_data)
    add_bar("Exact Resample (m=1/16)", "prep", r_ex, s_ex)

    r_sm = sum(mlp_scores(prep_opt1(g, 3))[0] == lbl for lbl, g, _ in real_data)
    s_sm = sum(mlp_scores(prep_opt1(g, 3))[0] == lbl for lbl, g in synth_data)
    add_bar("Exact + 5-tap Gain (m=3/32)", "prep", r_sm, s_sm)

    # Step 3 + Step 4 Multi-Scale winners
    def eval_opt1_pack(margins, strategy):
        r_preds = []
        for _, g, _ in real_data:
            ms = np.stack([mlp_scores(prep_opt1(g, n))[1] for n in margins], axis=0)
            r_preds.append(fuse_scores(ms, strategy))
        r_ok = sum(p == lbl for (lbl, _, _), p in zip(real_data, r_preds))
        s_ok = sum(
            fuse_scores(np.stack([mlp_scores(prep_opt1(g, n))[1] for n in margins], axis=0), strategy) == lbl
            for lbl, g in synth_data
        )
        return r_ok, s_ok, r_preds

    r_o1, s_o1, _ = eval_opt1_pack((1, 2, 4), "gap_weighted_vote")
    add_bar("Opt 1: (1/32,1/16,1/8) GW-Vote", "best", r_o1, s_o1)

    r_o1b, s_o1b, opt1b_preds = eval_opt1_pack((2, 3, 4), "score_gap_weighted")
    add_bar("Opt 1b: (1/16,3/32,1/8) GW-Score", "best", r_o1b, s_o1b)

    r_o2 = sum(
        fuse_scores(np.stack([mlp_scores(prep_opt2(g, n))[1] for n in (2, 3, 4)], axis=0), "gap_weighted_vote") == lbl
        for lbl, g, _ in real_data
    )
    s_o2 = sum(
        fuse_scores(np.stack([mlp_scores(prep_opt2(g, n))[1] for n in (2, 3, 4)], axis=0), "gap_weighted_vote") == lbl
        for lbl, g in synth_data
    )
    add_bar("Opt 2: Cross1+Smooth+Max Maj/GW", "best", r_o2, s_o2)

    # Confusion matrices & per-digit accuracy
    cm_base = np.zeros((10, 10), dtype=int)
    cm_imp = np.zeros((10, 10), dtype=int)
    for (lbl, _, rec), p_imp in zip(real_data, opt1b_preds):
        cm_base[lbl, rec["prediction"]] += 1
        cm_imp[lbl, p_imp] += 1

    # Build Bar Chart 1 SVG (Horizontal grouped bars for clean labels)
    row_h = 30
    chart1_h = len(bars) * row_h + 44
    c1_rows = []
    label_w = 215
    bar_max_w = 405
    for idx, (name, grp, r_pct, s_pct, r_ok, s_ok) in enumerate(bars):
        y = 26 + idx * row_h
        rw = r_pct / 100.0 * bar_max_w
        sw = s_pct / 100.0 * bar_max_w
        r_color = "var(--chart-2)" if grp == "best" else ("var(--chart-1)" if grp != "base" else "var(--muted-foreground)")
        s_color = "var(--chart-3)"
        s_op = "0.55" if grp == "base" else "0.88"
        fw = "600" if grp == "best" else "400"
        c1_rows.append(
            f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end" font-size="11.5" font-weight="{fw}" fill="var(--foreground)">{name}</text>'
            f'<rect x="{label_w}" y="{y + 1}" width="{rw:.1f}" height="10" rx="2.5" fill="{r_color}"/>'
            f'<text x="{label_w + rw + 5:.1f}" y="{y + 9.5}" font-size="10.5" font-weight="{fw}" fill="var(--foreground)">{r_pct:.1f}% ({r_ok}/50)</text>'
            f'<rect x="{label_w}" y="{y + 13}" width="{sw:.1f}" height="8" rx="2" fill="{s_color}" fill-opacity="{s_op}"/>'
            f'<text x="{label_w + sw + 5:.1f}" y="{y + 20.5}" font-size="9.5" fill="var(--muted-foreground)">{s_pct:.1f}% ({s_ok}/450)</text>'
        )
    grid_lines = []
    for tick in (0, 25, 50, 75, 100):
        tx = label_w + tick / 100.0 * bar_max_w
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="18" x2="{tx:.1f}" y2="{chart1_h - 14}" stroke="var(--border)" stroke-dasharray="2,3" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="13" text-anchor="middle" font-size="10" fill="var(--muted-foreground)">{tick}%</text>'
        )
    chart1_svg = f"""
    <svg width="100%" height="{chart1_h}" viewBox="0 0 700 {chart1_h}">
      {"".join(grid_lines)}
      {"".join(c1_rows)}
    </svg>
    """

    # Chart 2: Per-digit grouped vertical bars (Before vs After Opt 1b)
    c2_h = 192
    c2_elems = []
    plot_l, plot_t, plot_b, plot_w = 34, 24, 162, 650
    plot_h = plot_b - plot_t
    for tick in (0, 20, 40, 60, 80, 100):
        ty = plot_b - tick / 100.0 * plot_h
        c2_elems.append(
            f'<line x1="{plot_l}" y1="{ty:.1f}" x2="{plot_l + plot_w}" y2="{ty:.1f}" stroke="var(--border)" stroke-dasharray="2,3"/>'
            f'<text x="{plot_l - 6}" y="{ty + 3.5:.1f}" text-anchor="end" font-size="10" fill="var(--muted-foreground)">{tick}%</text>'
        )
    slot = plot_w / 10.0
    for d in range(10):
        b_pct = cm_base[d, d] * 20
        i_pct = cm_imp[d, d] * 20
        x0 = plot_l + d * slot + 12
        bh = b_pct / 100.0 * plot_h
        ih = i_pct / 100.0 * plot_h
        i_col = "var(--destructive)" if i_pct < b_pct else ("var(--success)" if i_pct > b_pct else "var(--chart-1)")
        c2_elems.append(
            f'<rect x="{x0:.1f}" y="{plot_b - bh:.1f}" width="18" height="{bh:.1f}" rx="3" fill="var(--muted-foreground)" fill-opacity="0.45"/>'
            f'<rect x="{x0 + 21:.1f}" y="{plot_b - ih:.1f}" width="18" height="{ih:.1f}" rx="3" fill="{i_col}"/>'
            f'<text x="{x0 + 19.5:.1f}" y="{plot_b + 16}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--foreground)">{d}</text>'
        )
        delta = i_pct - b_pct
        if delta != 0:
            sign = "+" if delta > 0 else ""
            d_col = "var(--success)" if delta > 0 else "var(--destructive)"
            c2_elems.append(
                f'<text x="{x0 + 30:.1f}" y="{plot_b - ih - 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{d_col}">{sign}{delta}%</text>'
            )
    chart2_svg = f'<svg width="100%" height="{c2_h}" viewBox="0 0 700 {c2_h}">{"".join(c2_elems)}</svg>'

    # Sample Cards: 4 Rescued + 6 Residual Errors
    rescued_specs = [
        (7, "Thin '1' faint (sum 30→121)"),
        (13, "Small 15×17 '2' (cell*8 bug)"),
        (37, "Hooked '7' rescued by m=1/8"),
        (41, "Small 15×21 '8' (cell*8 bug)"),
    ]
    rescued_cards = []
    for idx, note in rescued_specs:
        lbl, g, rec = real_data[idx]
        b_img = rec["modes"][rec["selected_mode"]]["image"]
        i_img = prep_opt1(g, 3).tolist()
        rescued_cards.append(
            f"""
            <div class="scard">
              <div class="scard-hd">#{idx:02d} True <b>{lbl}</b> · <span class="bad">{rec['prediction']}</span> → <span class="ok">{opt1b_preds[idx]}</span></div>
              <div class="scard-pair">
                <div>{render_svg_8x8(b_img, 54)}<div class="cap">Baseline</div></div>
                <div class="arr">→</div>
                <div>{render_svg_8x8(i_img, 54)}<div class="cap">Improved</div></div>
              </div>
              <div class="scard-note">{note}</div>
            </div>
            """
        )

    err_notes = {
        5: "Wide serif + full base '1' (OOD)",
        6: "Wide serif + full base '1' (OOD)",
        16: "Square digital-style '3' (9-like top)",
        18: "Tiny 12×18 slanted '3' (7-like tail)",
        19: "Borderline '3' loses to 9 (+496 bias)",
        35: "Deep left hook + vertical stem '7'",
    }
    err_cards = []
    for idx in (5, 6, 16, 18, 19, 35):
        lbl, g, _ = real_data[idx]
        i_img = prep_opt1(g, 3).tolist()
        err_cards.append(
            f"""
            <div class="ecard">
              <div class="scard-hd">#{idx:02d} True <b>{lbl}</b> → <span class="bad">{opt1b_preds[idx]}</span></div>
              {render_svg_8x8(i_img, 56)}
              <div class="scard-note">{err_notes[idx]}</div>
            </div>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: var(--font-sans); color: var(--foreground); font-size: 13px; line-height: 1.45; }}
  .wrap {{ display: flex; flex-direction: column; gap: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 11px; color: var(--muted-foreground); margin-top: 2px; }}
  .ok {{ color: var(--success); font-weight: 700; }}
  .bad {{ color: var(--destructive); font-weight: 700; }}
  .box {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; }}
  .box-title {{ font-size: 13.5px; font-weight: 700; margin-bottom: 2px; }}
  .box-sub {{ font-size: 11.5px; color: var(--muted-foreground); margin-bottom: 10px; }}
  .legend {{ display: flex; gap: 16px; font-size: 11px; color: var(--muted-foreground); margin-bottom: 6px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  table.cm {{ width: 100%; border-collapse: collapse; font-family: var(--font-mono); font-size: 11px; text-align: center; }}
  table.cm th {{ color: var(--muted-foreground); font-weight: 600; padding: 3px 2px; }}
  table.cm td {{ padding: 3px 2px; border: 1px solid var(--border); border-radius: 2px; }}
  td.cm-zero {{ color: var(--muted-foreground); opacity: 0.35; }}
  td.cm-ok {{ background: color-mix(in srgb, var(--success) 24%, transparent); color: var(--foreground); font-weight: 700; }}
  td.cm-ok-5 {{ background: color-mix(in srgb, var(--success) 38%, transparent); }}
  td.cm-err {{ background: color-mix(in srgb, var(--destructive) 30%, transparent); color: var(--destructive); font-weight: 700; }}
  .rescued-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .err-grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; }}
  .scard, .ecard {{ background: var(--secondary); border: 1px solid var(--border); border-radius: var(--radius); padding: 8px; text-align: center; }}
  .scard-hd {{ font-size: 11px; margin-bottom: 6px; }}
  .scard-pair {{ display: flex; align-items: center; justify-content: center; gap: 4px; }}
  .arr {{ font-size: 12px; color: var(--muted-foreground); }}
  .cap {{ font-size: 9.5px; color: var(--muted-foreground); margin-top: 2px; }}
  .scard-note {{ font-size: 10px; color: var(--muted-foreground); margin-top: 5px; line-height: 1.3; }}
  .pxgrid {{ display: inline-block; color: var(--foreground); border: 1px solid var(--border); border-radius: 4px; }}
  @media (max-width: 600px) {{
    .kpis, .grid2 {{ grid-template-columns: repeat(2, 1fr); }}
    .rescued-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .err-grid {{ grid-template-columns: repeat(3, 1fr); }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Step 2 Hardware Parity</div>
      <div class="kpi-val ok">50/50</div>
      <div class="kpi-sub">100% bit-exact (C &amp; Python)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Real LCD Accuracy (Frozen MLP)</div>
      <div class="kpi-val ok">88.0%</div>
      <div class="kpi-sub">70.0% → 88.0% (+18.0%, 44/50)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Synthetic Multi-Writer (N=450)</div>
      <div class="kpi-val ok">77.1%</div>
      <div class="kpi-sub">66.4% → 77.1% (+10.7%, Opt 1)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Duplicate Multi-Scale Modes</div>
      <div class="kpi-val">14%</div>
      <div class="kpi-sub">Baseline 92% (46/50) → 7/50</div>
    </div>
  </div>

  <div class="box">
    <div class="box-title">Overall Accuracy: Real PIC Dataset (N=50) vs Synthetic Thin-Stroke Benchmark (N=450)</div>
    <div class="box-sub">Original INT8 MLP weights (weights.h) kept frozen; comparing preprocessing and multi-scale fusion strategies</div>
    <div class="legend">
      <span><i class="dot" style="background:var(--muted-foreground)"></i>Baseline (Real N=50)</span>
      <span><i class="dot" style="background:var(--chart-1)"></i>Single-Stage / Strategy Only (Real)</span>
      <span><i class="dot" style="background:var(--chart-2)"></i>Top Combined Pipelines (Real)</span>
      <span><i class="dot" style="background:var(--chart-3)"></i>Synthetic Benchmark (N=450)</span>
    </div>
    {chart1_svg}
  </div>

  <div class="box">
    <div class="box-title">Per-Digit Accuracy (0–9, 5 Samples Each): Baseline (70%) vs Improved Opt 1b (88%)</div>
    <div class="box-sub">7 digits reach 100% (0, 2, 4, 5, 6, 8, 9); Digit 7 jumps 20% → 80% (+60%), Digits 2 &amp; 8 gain +40%</div>
    <div class="legend">
      <span><i class="dot" style="background:var(--muted-foreground);opacity:0.5"></i>Baseline PIC (Max Gap)</span>
      <span><i class="dot" style="background:var(--success)"></i>Improved</span>
      <span><i class="dot" style="background:var(--chart-1)"></i>Maintained 100%</span>
      <span><i class="dot" style="background:var(--destructive)"></i>Lower (Digit 3: 60% → 40%)</span>
    </div>
    {chart2_svg}
  </div>

  <div class="grid2">
    {build_cm_html(cm_base, "Confusion Matrix — Baseline (35/50, 70%)", "Rows = True, Cols = Pred; faint strokes pull toward 0/4/5")}
    {build_cm_html(cm_imp, "Confusion Matrix — Improved (44/50, 88%)", "Errors drop from 15 to 6; digits 0/2/4/5/6/8/9 at 100%")}
  </div>

  <div class="box">
    <div class="box-title">Key Rescued Samples (Baseline 8×8 → Improved 8×8)</div>
    <div class="box-sub">Exact fractional resampling removes cell×8 jumps; 5-tap bit-shift filter restores sklearn-like stroke energy</div>
    <div class="rescued-grid">{"".join(rescued_cards)}</div>
  </div>

  <div class="box">
    <div class="box-title">All 6 Residual Misclassified Samples (12% Remaining Error)</div>
    <div class="box-sub">Primarily handwriting style gaps vs sklearn digits (wide-base serif 1, boxy 3, hooked crossbar-less 7)</div>
    <div class="err-grid">{"".join(err_cards)}</div>
  </div>
</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
