"""Matplotlib figures and the static Plotly dashboard (docs/). Every plotted number comes from the pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .chm_cog_reader import CHMWindow

NAVY = "#1f4e78"
RED = "#c0392b"
GREEN = "#27ae60"
ORANGE = "#d35400"
GREY = "#7f8c8d"
INK = "#2c3e50"
PURPLE = "#7d3c98"
CROP_MARGIN_M = 250.0


def _apply_rc() -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def _crop(chm: CHMWindow, fence: pd.Series, raster: np.ndarray) -> tuple[np.ndarray, list[float]]:
    x, y = chm.x_local_m, chm.y_local_m
    ix = (x >= fence["x_min_m"] - CROP_MARGIN_M) & (x <= fence["x_max_m"] + CROP_MARGIN_M)
    iy = (y >= fence["y_min_m"] - CROP_MARGIN_M) & (y <= fence["y_max_m"] + CROP_MARGIN_M)
    sub = raster[np.ix_(iy, ix)]
    h = 0.5 * chm.pixel_size_m
    return sub, [float(x[ix][0] - h), float(x[ix][-1] + h), float(y[iy][0] - h), float(y[iy][-1] + h)]


def _snapshot_choice(snaps: pd.DataFrame) -> str:
    """Morning time on the clearest day with the most predicted dropouts (ties: the earliest)."""
    counts = snaps.groupby("interval_start_local")["dropout"].sum()
    return str(counts.idxmax())


def generate_all_figures(
    chm: CHMWindow,
    canopy: np.ndarray,
    lay: dict[str, pd.DataFrame],
    df15: pd.DataFrame,
    df_pac: pd.DataFrame,
    pac: dict,
    sens: pd.DataFrame,
    snaps: pd.DataFrame,
    days: pd.DataFrame,
    pooled: dict,
    img_dir: Path,
) -> None:
    """Write the four figures in docs/img/."""
    img_dir.mkdir(parents=True, exist_ok=True)
    _apply_rc()
    fence = lay["fence"].iloc[0]
    blocks = lay["blocks"]

    # 1. Site map: real CHM with the hypothetical layout, and the analysis footprint at one morning interval
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))
    sub, ext = _crop(chm, fence, chm.canopy_height_m)
    im = ax1.imshow(sub, origin="lower", extent=ext, cmap="YlGn", vmin=0.0, vmax=25.0)
    fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.02).set_label("CHM canopy height [m]")
    for r in blocks.itertuples():
        ax1.add_patch(plt.Rectangle((r.x_first_axis_m - 1.2, r.y_south_m), r.x_last_axis_m - r.x_first_axis_m + 2.4,
                                    r.y_north_m - r.y_south_m, fill=False, ec=NAVY, lw=1.1))
        ax1.text(r.x_centre_m, r.y_centre_m, r.block_id, ha="center", va="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax1.add_patch(plt.Rectangle((fence["x_min_m"], fence["y_min_m"]), fence["x_max_m"] - fence["x_min_m"],
                                fence["y_max_m"] - fence["y_min_m"], fill=False, ec=RED, ls="--", lw=1.0, label="Fence (canopy inside cleared)"))
    ax1.set_xlabel("Local x [m] (east)")
    ax1.set_ylabel("Local y [m] (north)")
    ax1.set_title("Meta/WRI CHM around a hypothetical tracker plant", fontsize=9.8)
    ax1.legend(loc="lower left", fontsize=7.6)

    if not snaps.empty:
        t_sel = _snapshot_choice(snaps)
        s = snaps[snaps["interval_start_local"] == t_sel]
        sub2, ext2 = _crop(chm, fence, canopy)
        ax2.imshow(np.where(sub2 > 2.0, 1.0, 0.0), origin="lower", extent=ext2, cmap="Greens", vmin=0.0, vmax=2.5, alpha=0.6)
        state = np.where(s["dropout"], "dropout", np.where(s["shaded_modules"] > 0, "shaded", "unshaded"))
        styles = {"unshaded": (GREEN, 0.9, "Unshaded string"), "shaded": (ORANGE, 1.6, "Behind canopy, still delivering"),
                  "dropout": (RED, 2.0, "Predicted SCADA dropout")}
        for key, (col, lw, lbl) in styles.items():
            g = s[state == key]
            if len(g):
                ax2.vlines(g["x_axis_m"], g["y_start_m"] + 0.6, g["y_end_m"] - 0.6, colors=col, lw=lw, label=f"{lbl} ({len(g)})")
        e, a = float(s["solar_elev_deg"].iloc[0]), float(s["solar_azim_deg"].iloc[0])
        ax2.set_xlim(ext2[0], ext2[1])
        ax2.set_ylim(ext2[2], ext2[3])
        ax2.set_title(f"Analysis raycast {days.sort_values('beam_share').iloc[-1]['date']} {t_sel} (elev {e:.1f} deg, azim {a:.0f} deg)",
                      fontsize=9.8)
        ax2.legend(loc="lower left", fontsize=7.4)
        ax2.set_xlabel("Local x [m] (east)")
    _save(fig, img_dir / "chm_site_map.png")

    # 2. Analysis dropouts vs synthetic SCADA
    fig, (ax_ts, ax_sc) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    v = df15[df15["valid"]]
    blk = v.groupby("block_id")["scada_dropout_strings"].sum().idxmax()
    dates = sorted(days["date"])
    over = days[days["sky"] == "overcast"]["date"].tolist()
    i0 = max(0, dates.index(over[0]) - 2) if over else 0
    win = dates[i0 : i0 + 4]
    ts = df15[(df15["block_id"] == blk) & df15["date_local"].isin(win)].copy()
    ts["t"] = pd.to_datetime(ts["interval_start_local"])
    ax_g = ax_ts.twinx()
    ax_g.fill_between(ts["t"], ts["poa_meas_wm2"], 0.0, color=GREY, alpha=0.15, step="post")
    ax_g.set_ylabel("POA [W/m2]", color=GREY)
    ax_g.tick_params(axis="y", colors=GREY)
    ax_g.set_ylim(0, max(1.0, float(ts["poa_meas_wm2"].max())) * 1.1)
    ax_ts.step(ts["t"], ts["model_dropout_strings"], where="post", color=NAVY, lw=1.4, label="Analysis raycaster")
    ax_ts.step(ts["t"], ts["scada_dropout_strings"], where="post", color=RED, lw=1.1, ls="--", label="Synthetic SCADA")
    ax_ts.set_ylabel(f"Dropout strings on {blk} [count / 112]")
    ax_ts.set_title(f"{blk}, {win[0]} to {win[-1]} (days: " + ", ".join(days.set_index("date").loc[win, "sky"]) + ")", fontsize=9.6)
    ax_ts.grid(alpha=0.25)
    ax_ts.legend(loc="upper right")
    fig.autofmt_xdate()

    q = 1.0 - v["poa_beam"] / v["poa_total"].replace(0.0, np.nan)
    sc = ax_sc.scatter(v["model_dropout_strings"], v["scada_dropout_strings"], c=q, cmap="viridis", vmin=0.0, vmax=1.0, s=16, alpha=0.75)
    fig.colorbar(sc, ax=ax_sc, fraction=0.05, pad=0.02).set_label("Diffuse share of POA")
    lim = float(max(v["model_dropout_strings"].max(), v["scada_dropout_strings"].max(), 1)) + 3
    ax_sc.plot([0, lim], [0, lim], color=INK, ls="--", lw=1.0)
    ax_sc.set_xlim(-2, lim)
    ax_sc.set_ylim(-2, lim)
    ax_sc.text(0.04, 0.95, f"All blocks, {pooled['n_intervals']} block-intervals\nR² = {pooled['r2']:.2f}, F1 = {pooled['f1']:.2f}\n"
               f"precision {pooled['precision']:.2f}, recall {pooled['recall']:.2f}", transform=ax_sc.transAxes, va="top", fontsize=8.2,
               bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec=GREY))
    ax_sc.set_xlabel("Analysis raycaster dropout strings")
    ax_sc.set_ylabel("Synthetic SCADA dropout strings")
    ax_sc.set_title("15-minute dropout counts, valid intervals", fontsize=9.6)
    ax_sc.grid(alpha=0.25)
    _save(fig, img_dir / "dropouts_model_vs_scada.png")

    # 3. PAC reconciliation by block
    fig, (ax_pr, ax_ls) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    p = pac["plant"]
    labels = list(df_pac["block_id"]) + ["Plant"]
    raw = list(df_pac["pr_raw_pct"]) + [p["pr_raw_pct"]]
    cor = list(df_pac["pr_raw_canopy_corrected_pct"]) + [p["pr_raw_canopy_corrected_pct"]]
    ver = list(df_pac["pr_verified_pct"]) + [p["pr_verified_pct"]]
    exp_ = list(df_pac["pr_expected_after_exclusion_pct"]) + [p["pr_expected_after_exclusion_pct"]]
    thr = list(df_pac["pac_threshold_pct"]) + [p["pac_threshold_pct"]]
    thr_raw = list(df_pac["pac_threshold_raw_pct"]) + [p["pac_threshold_raw_pct"]]
    x = np.arange(len(labels))
    ax_pr.bar(x - 0.27, raw, 0.26, color=GREY, label="Raw PR")
    ax_pr.bar(x, cor, 0.26, color=GREEN, alpha=0.6, label="Raw + true canopy loss (no exclusion)")
    ax_pr.bar(x + 0.27, ver, 0.26, color=NAVY, label="PR after canopy exclusion")
    ax_pr.scatter(x + 0.27, exp_, marker="_", s=300, color=GREEN, lw=2.2, zorder=4, label="Expected PR (same intervals)")
    ax_pr.scatter(np.r_[x, x + 0.27], thr_raw + thr, marker="_", s=300, color=RED, lw=1.6, zorder=4,
                  label=f"PAC threshold ({p['tolerance_rel'] * 100:.0f} % tolerance, same intervals)")
    lo = min(min(raw), min(thr)) - 1.5
    ax_pr.set_ylim(lo, max(exp_) + 3.0)  # room for the legend above the expected-PR marks
    ax_pr.set_xticks(x, labels)
    ax_pr.set_ylabel("Temperature-corrected PR [%]")
    ax_pr.set_title("PAC PR by block (14 days, September 2025 weather)", fontsize=9.6)
    ax_pr.grid(axis="y", alpha=0.25)
    ax_pr.legend(loc="upper left", fontsize=7.4, ncol=2)

    xb = np.arange(len(df_pac))
    w = 0.2
    ax_ls.bar(xb - 1.5 * w, df_pac["forest_loss_true_pp"], w, color=GREEN, label="Off-site canopy, true")
    ax_ls.bar(xb - 0.5 * w, df_pac["forest_loss_model_pp"], w, color=GREEN, alpha=0.45, hatch="//", label="Off-site canopy, analysis")
    ax_ls.bar(xb + 0.5 * w, df_pac["row_loss_true_pp"], w, color=ORANGE, label="Row shading, true")
    ax_ls.bar(xb + 1.5 * w, df_pac["row_loss_model_pp"], w, color=ORANGE, alpha=0.45, hatch="//", label="Row shading, analysis")
    ax_ls.set_xticks(xb, df_pac["block_id"])
    ax_ls.set_ylabel("PR loss vs design model [pp]")
    ax_ls.set_title("Loss attribution: injected (true) vs analysis estimate", fontsize=9.6)
    ax_ls.grid(axis="y", alpha=0.25)
    ax_ls.legend(loc="upper left", fontsize=7.4)
    _save(fig, img_dir / "pac_pr_reconciliation.png")

    # 4. Straight-edge setback sensitivity
    if not sens.empty:
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.6, 4.3))
        heights = sorted(sens["tree_height_m"].unique())
        cmap = plt.get_cmap("viridis")
        for i, h in enumerate(heights):
            g = sens[sens["tree_height_m"] == h].sort_values("setback_m")
            col = cmap(i / max(1, len(heights) - 1))
            ax_a.plot(g["setback_m"], g["pac_block_loss_pct"], marker="o", ms=3.5, color=col, label=f"H = {h:.0f} m")
            ax_a.plot(g["setback_m"], g["annual_block_loss_pct"], ls=":", color=col)
            ax_b.plot(g["setback_m"], g["pac_to_annual_ratio"], marker="o", ms=3.5, color=col, label=f"H = {h:.0f} m")
        ax_a.set_xlabel("Setback from the eastern tracker axis to the forest edge [m]")
        ax_a.set_ylabel("Block energy loss [%]")
        ax_a.set_title("Straight N-S forest edge: PAC window (solid) vs 2024 year (dotted)", fontsize=9.4)
        ax_a.grid(alpha=0.25)
        ax_a.legend(fontsize=7.2, ncol=2)
        ax_b.axhline(1.0, color=GREY, lw=0.9, ls="--")
        ax_b.set_xlabel("Setback [m]")
        ax_b.set_ylabel("PAC-window loss / annual loss [-]")
        ax_b.set_title("September test loss relative to the annual loss (1 = same)", fontsize=9.4)
        ax_b.grid(alpha=0.25)
        _save(fig, img_dir / "canopy_edge_sensitivity.png")


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Canopy and row shading in a PAC test</title>
<meta name="description" content="Off-site forest shading from the Meta/WRI canopy height map, row-to-row shading on cross-slopes, and an IEC 61724-1 PAC PR reconciliation on a synthetic tracker plant.">
<style>
:root {
  color-scheme: light;
  --page: #fdfdfc; --surface: #ffffff; --ink: #111315; --ink2: #4a4f55; --muted: #7f8c8d;
  --grid: #e6e6e2; --axis: #c4c4bc; --ring: rgba(17,19,21,0.10); --accent: #1f4e78;
  --s1: #1f4e78; --s2: #c0392b; --s3: #27ae60; --s4: #d35400;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.52 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 26px 16px 64px; }
h1 { font-size: 1.6rem; margin: 0 0 8px; line-height: 1.25; }
h2 { font-size: 1.15rem; margin: 32px 0 6px; }
p { color: var(--ink2); margin: 6px 0 12px; max-width: 90ch; }
a { color: var(--accent); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 14px 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 11px; margin: 16px 0; }
.tile .v { font-size: 1.3rem; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .l { color: var(--ink2); font-size: 0.83rem; margin-top: 2px; }
.plot { width: 100%; height: 420px; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }
.ctrl { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; color: var(--ink2); font-size: 0.88rem; margin: 6px 0; }
input[type="range"] { accent-color: var(--accent); width: min(420px, 100%); }
select { font: inherit; padding: 4px 8px; border-radius: 6px; border: 1px solid var(--ring); background: var(--surface); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.83rem; }
th, td { border-bottom: 1px solid var(--grid); padding: 6px 8px; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink2); font-weight: 600; }
.note { font-size: 0.83rem; color: var(--muted); }
.warn { border-left: 3px solid var(--s1); padding-left: 11px; }
</style>
</head>
<body>
<main>
<h1>Off-site canopy vs row-to-row shading in an autumn PAC test</h1>
<p>A hypothetical single-axis tracker plant placed next to a real forest edge in central Poland. Canopy heights come from
the Meta/WRI 1 m Canopy Height Map (derived from satellite RGB imagery by a model trained on aerial lidar), weather from
ERA5. The plant, its terrain, its pile survey and its SCADA data are synthetic. The SCADA simulator uses the same canopy
ray test and row-shading geometry as the analysis, so the model-vs-SCADA comparisons below are a consistency check of the
canopy height error, crown transmittance, sample points, tube heights and electrical model, not an independent validation
of the shading geometry. Code and data:
<a href="https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification">github.com/kwwaleszczynski-del/pv-canopy-pac-verification</a>.</p>
<p class="warn">Every number on this page is read from <code>data.js</code>, which the Python pipeline writes from the same
results as <code>results/</code> and the README. Nothing is recomputed in the browser.</p>
<div class="tiles" id="tiles"></div>

<h2>1. Analysis raycast on the clearest campaign morning</h2>
<div class="card">
  <div class="ctrl"><span>Time (local)</span><input type="range" id="snap" min="0" max="0" step="1" value="0"><strong id="snap-lbl"></strong></div>
  <div id="plot-map" class="plot" style="height: 520px"></div>
</div>

<h2>2. Analysis dropouts vs synthetic SCADA</h2>
<div class="card" style="margin-bottom: 14px;">
  <div class="ctrl"><span>Block</span><select id="blk"></select></div>
  <div id="plot-ts" class="plot"></div>
</div>
<div class="two">
  <div class="card"><div id="plot-sc" class="plot"></div></div>
  <div class="card scroll"><table id="tbl-val"></table></div>
</div>

<h2>3. PAC PR reconciliation and loss attribution</h2>
<div class="two">
  <div class="card"><div id="plot-pr" class="plot"></div></div>
  <div class="card"><div id="plot-loss" class="plot"></div></div>
</div>
<div class="card scroll" style="margin-top: 14px;"><table id="tbl-pac"></table></div>

<h2>4. Straight-edge setback sensitivity and pile survey</h2>
<div class="two">
  <div class="card"><div id="plot-sens" class="plot"></div></div>
  <div class="card scroll"><table id="tbl-piles"></table></div>
</div>
<p class="note" style="margin-top: 24px;">CHM: Meta and WRI (2024), High Resolution Canopy Height Maps, CC BY 4.0, source imagery (c) Maxar.
Weather: ERA5 via the Open-Meteo archive API. MIT licence for the code.</p>
</main>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script src="data.js"></script>
<script>
const D = window.DATA;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const f = (x, d = 2) => x == null || Number.isNaN(x) ? "n/a" : Number(x).toFixed(d);
const sg = (x, d = 2) => (x >= 0 ? "+" : "") + f(x, d);
const cfg = {responsive: true, displaylogo: false};
// title at the top of the margin, legend in its own band between title and plot (taller on phones, where it wraps)
const base = extra => {
  const out = Object.assign({paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
    font: {family: "system-ui, sans-serif", color: css("--ink2"), size: 12},
    margin: {l: 56, r: 24, t: innerWidth < 640 ? 104 : 72, b: 46},
    legend: {orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: {size: 11}}}, extra);
  if (out.title) out.title = Object.assign({x: 0.01, xanchor: "left", y: 1, yanchor: "top", pad: {t: 10}}, out.title);
  return out;
};
const ax = extra => Object.assign({gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false}, extra);

function tiles() {
  const p = D.headline.pac_plant, v = D.headline.dropout_validation_all_blocks;
  const items = [
    [`${f(p.pr_raw_pct)} % → ${f(p.pr_verified_pct)} %`, `Plant PR raw (PAC ${p.pac_pass_raw ? "pass" : "fail"}) → after canopy exclusion (expected ${f(p.pr_expected_after_exclusion_pct)} %, PAC ${p.pac_pass ? "pass" : "fail"}, margin ${sg(p.margin_after_excl_pp)} pp)`],
    [`${f(p.pr_raw_canopy_corrected_pct)} %`, `Raw PR + true canopy loss only, no exclusion: PAC ${p.pac_pass_canopy_corrected ? "pass" : "fail"} vs ${f(p.pac_threshold_raw_pct)} %. The exclusion closes ${f(p.gap_closed_by_exclusion_pp)} pp, of which ${f(p.gap_closed_rows_pp)} pp is row-shading loss`],
    [`${f(p.forest_loss_true_pp)} pp`, `Off-site canopy loss, plant (analysis prediction ${f(p.forest_loss_model_pp)} pp)`],
    [`${f(p.row_loss_true_pp)} pp`, `Row-to-row shading loss under flat-terrain backtracking (analysis prediction ${f(p.row_loss_model_pp)} pp)`],
    [`R² ${f(v.r2)} / F1 ${f(v.f1)}`, `Analysis dropouts vs synthetic SCADA, ${v.n_intervals} block-intervals (low-sun baseline without ray tracing: F1 ${f(D.headline.dropout_baseline.scores.f1)})`],
    [`${f(p.excluded_share_pct, 1)} %`, `Share of valid block-intervals removed by the canopy exclusion rule`]
  ];
  document.getElementById("tiles").innerHTML = items.map(x => `<div class="card tile"><div class="v">${x[0]}</div><div class="l">${x[1]}</div></div>`).join("");
}

function map() {
  const S = D.snapshots, C = D.canopy;
  const slider = document.getElementById("snap");
  slider.max = S.times.length - 1;
  slider.value = S.default_index;
  const draw = () => {
    const i = Number(slider.value), st = S.states[i];
    document.getElementById("snap-lbl").textContent = `${S.date} ${S.times[i]} (elev ${f(S.elev[i], 1)}°, azim ${f(S.azim[i], 0)}°)`;
    const groups = {0: ["Unshaded", css("--s3")], 1: ["Behind canopy, delivering", css("--s4")], 2: ["Predicted dropout", css("--s2")]};
    const tr = [{type: "heatmap", x: C.x, y: C.y, z: C.z, colorscale: "Greens", zmin: 0, zmax: 25, showscale: false, hoverinfo: "skip", opacity: 0.55}];
    for (const k of [0, 1, 2]) {
      const xs = [], ys = [];
      S.strings.x.forEach((x, j) => { if (st[j] === k) { xs.push(x, x, null); ys.push(S.strings.y0[j], S.strings.y1[j], null); } });
      tr.push({type: "scatter", mode: "lines", x: xs, y: ys, name: `${groups[k][0]} (${st.filter(s => s === k).length})`, line: {color: groups[k][1], width: k ? 2.4 : 1.2}});
    }
    D.blocks.forEach(b => tr.push({type: "scatter", mode: "text", x: [b.x_centre_m], y: [b.y_centre_m], text: [b.block_id], showlegend: false, textfont: {color: css("--s1"), size: 13}}));
    Plotly.react("plot-map", tr, base({xaxis: ax({title: {text: "Local x [m] (east)"}, scaleanchor: "y"}), yaxis: ax({title: {text: "Local y [m] (north)"}})}), cfg);
  };
  slider.addEventListener("input", draw);
  draw();
}

function timeseries() {
  const sel = document.getElementById("blk");
  sel.innerHTML = D.blocks.map(b => `<option${b.block_id === D.ts.default_block ? " selected" : ""}>${b.block_id}</option>`).join("");
  const draw = () => {
    const T = D.ts.blocks[sel.value];
    Plotly.react("plot-ts", [
      {type: "scatter", mode: "lines", x: D.ts.t, y: T.model, name: "Analysis raycaster", line: {color: css("--s1"), shape: "hv"}},
      {type: "scatter", mode: "lines", x: D.ts.t, y: T.scada, name: "Synthetic SCADA", line: {color: css("--s2"), dash: "dot", shape: "hv"}},
      {type: "scatter", mode: "lines", x: D.ts.t, y: D.ts.poa, name: "POA [W/m²] (right)", yaxis: "y2", line: {color: css("--muted"), width: 1}}
    ], base({xaxis: ax({type: "date"}), yaxis: ax({title: {text: "Dropout strings [count / 112]"}}),
      yaxis2: ax({overlaying: "y", side: "right", showgrid: false, title: {text: "POA [W/m²]"}}), margin: {l: 56, r: 56, t: innerWidth < 640 ? 104 : 72, b: 46}}), cfg);
  };
  sel.addEventListener("change", draw);
  draw();
  const SC = D.scatter, v = D.headline.dropout_validation_all_blocks;
  const lim = Math.max(...SC.model, ...SC.scada, 1) + 3;
  Plotly.react("plot-sc", [
    {type: "scatter", mode: "markers", x: SC.model, y: SC.scada, text: SC.label, name: "Valid block-intervals",
     marker: {color: SC.q, colorscale: "Viridis", cmin: 0, cmax: 1, size: 7, opacity: 0.7, colorbar: {title: {text: "diffuse<br>share"}}}},
    {type: "scatter", mode: "lines", x: [0, lim], y: [0, lim], name: "1:1", line: {color: css("--ink"), dash: "dash", width: 1}}
  ], base({title: {text: `R² ${f(v.r2)}, F1 ${f(v.f1)}`, font: {size: 13}}, xaxis: ax({title: {text: "Analysis dropout strings"}}),
    yaxis: ax({title: {text: "SCADA dropout strings"}})}), cfg);
  document.getElementById("tbl-val").innerHTML = "<thead><tr><th>Scope</th><th>Intervals</th><th>R²</th><th>F1</th><th>Precision</th><th>Recall</th><th>MAE</th></tr></thead><tbody>" +
    D.validation.map(r => `<tr><td>${r.scope}</td><td>${r.n_intervals}</td><td>${f(r.r2)}</td><td>${f(r.f1)}</td><td>${f(r.precision)}</td><td>${f(r.recall)}</td><td>${f(r.mae_strings)}</td></tr>`).join("") + "</tbody>";
}

function pacSection() {
  const B = D.blocks_pac, p = D.headline.pac_plant;
  const lab = B.map(r => r.block_id).concat(["Plant"]);
  const col = (k, pk) => B.map(r => r[k]).concat([p[pk || k]]);
  Plotly.react("plot-pr", [
    {type: "bar", x: lab, y: col("pr_raw_pct"), name: "Raw PR", marker: {color: css("--muted")}},
    {type: "bar", x: lab, y: col("pr_raw_canopy_corrected_pct"), name: "Raw + canopy loss only", marker: {color: css("--s3"), opacity: 0.6}},
    {type: "bar", x: lab, y: col("pr_verified_pct"), name: "After canopy exclusion", marker: {color: css("--s1")}},
    {type: "scatter", mode: "markers", x: lab, y: col("pr_expected_after_exclusion_pct"), name: "Expected (same intervals)", marker: {symbol: "line-ew-open", size: 26, color: css("--s3"), line: {width: 3}}},
    {type: "scatter", mode: "markers", x: lab, y: col("pac_threshold_pct"), name: "PAC threshold (after excl.)", marker: {symbol: "line-ew-open", size: 26, color: css("--s2"), line: {width: 2}}},
    {type: "scatter", mode: "markers", x: lab, y: col("pac_threshold_raw_pct"), name: "PAC threshold (all intervals)", marker: {symbol: "line-ew-open", size: 26, color: css("--s2"), opacity: 0.5, line: {width: 2}}}
  ], base({barmode: "group", yaxis: ax({title: {text: "Temperature-corrected PR [%]"}, range: [Math.min(...col("pr_raw_pct")) - 1.5, Math.max(...col("pr_expected_after_exclusion_pct")) + 1]})}), cfg);
  const ids = B.map(r => r.block_id);
  Plotly.react("plot-loss", [
    {type: "bar", x: ids, y: B.map(r => r.forest_loss_true_pp), name: "Canopy, true", marker: {color: css("--s3")}},
    {type: "bar", x: ids, y: B.map(r => r.forest_loss_model_pp), name: "Canopy, analysis", marker: {color: css("--s3"), opacity: 0.45}},
    {type: "bar", x: ids, y: B.map(r => r.row_loss_true_pp), name: "Row shading, true", marker: {color: css("--s4")}},
    {type: "bar", x: ids, y: B.map(r => r.row_loss_model_pp), name: "Row shading, analysis", marker: {color: css("--s4"), opacity: 0.45}}
  ], base({barmode: "group", yaxis: ax({title: {text: "PR loss vs design model [pp]"}})}), cfg);
  document.getElementById("tbl-pac").innerHTML = "<thead><tr><th>Block</th><th>Nearest canopy [m]</th><th>E-W slope [%]</th><th>Expected [%]</th><th>Raw [%]</th><th>Raw + canopy loss [%]</th><th>PAC w/o excl.</th><th>Excluded</th><th>After excl. [%]</th><th>vs exp. [pp]</th><th>PAC</th><th>Margin [pp]</th></tr></thead><tbody>" +
    B.map(r => `<tr><td>${r.block_id}</td><td>${f(r.nearest_canopy_m, 0)}</td><td>${f(r.fitted_cross_slope_pct)}</td><td>${f(r.pr_expected_pct)}</td><td>${f(r.pr_raw_pct)}</td><td>${f(r.pr_raw_canopy_corrected_pct)}</td><td>${r.pac_pass_canopy_corrected ? "pass" : "fail"}</td><td>${r.excluded_intervals} / ${r.valid_intervals}</td><td>${f(r.pr_verified_pct)}</td><td>${sg(r.verified_vs_expected_pp)}</td><td>${r.pac_pass ? "pass" : "fail"}</td><td>${sg(r.margin_after_excl_pp)}</td></tr>`).join("") + "</tbody>";
}

function sensSection() {
  const S = D.sensitivity;
  if (S.length) {
    Plotly.react("plot-sens", S.map(c => ({type: "scatter", mode: "lines+markers", x: c.setback_m, y: c.pac_loss_pct, name: `H = ${c.tree_height_m} m`})),
      base({title: {text: "Straight edge: block loss in the PAC window [%]", font: {size: 13}}, xaxis: ax({title: {text: "Setback [m]"}}), yaxis: ax({title: {text: "Block energy loss [%]"}})}), cfg);
  }
  document.getElementById("tbl-piles").innerHTML = "<thead><tr><th>Block</th><th>Piles</th><th>N-S [%]</th><th>E-W [%]</th><th>Pile RMS [mm]</th><th>Max dev. [mm]</th></tr></thead><tbody>" +
    D.piles.map(r => `<tr><td>${r.block_id}</td><td>${r.n_piles_total}</td><td>${f(r.mean_slope_ns_pct)}</td><td>${f(r.mean_slope_ew_pct)}</td><td>${f(r.pile_rms_mm, 1)}</td><td>${f(r.max_pile_dev_mm, 1)}</td></tr>`).join("") + "</tbody>";
}

tiles(); map(); timeseries(); pacSection(); sensSection();
</script>
</body>
</html>
"""


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def write_dashboard_assets(
    verification: dict,
    df_pac: pd.DataFrame,
    pile_summary: pd.DataFrame,
    df15: pd.DataFrame,
    df_val: pd.DataFrame,
    sens: pd.DataFrame,
    snaps: pd.DataFrame,
    lay: dict[str, pd.DataFrame],
    docs_dir: Path,
    canopy_coarse: dict | None = None,
) -> dict:
    """Write docs/data.js, docs/index.html and docs/.nojekyll; return the payload."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    v = df15[df15["valid"]]
    t_all = df15.drop_duplicates("interval_start_local")["interval_start_local"].tolist()
    ts_blocks = {}
    for bid, g in df15.groupby("block_id"):
        ts_blocks[bid] = {"model": g["model_dropout_strings"].astype(int).tolist(), "scada": g["scada_dropout_strings"].astype(int).tolist()}
    snap_payload = {}
    if not snaps.empty:
        times = list(dict.fromkeys(snaps["interval_start_local"]))
        first = snaps[snaps["interval_start_local"] == times[0]]
        states = []
        for t in times:
            s = snaps[snaps["interval_start_local"] == t]
            states.append(np.where(s["dropout"], 2, np.where(s["shaded_modules"] > 0, 1, 0)).astype(int).tolist())
        counts = [int(sum(1 for x in st if x == 2)) for st in states]
        per_t = snaps.drop_duplicates("interval_start_local")
        snap_payload = {
            "date": verification["headline"]["campaign"]["clearest_day"],
            "times": times,
            "default_index": int(np.argmax(counts)),
            "elev": per_t["solar_elev_deg"].round(2).tolist(),
            "azim": per_t["solar_azim_deg"].round(1).tolist(),
            "strings": {"x": first["x_axis_m"].round(2).tolist(), "y0": first["y_start_m"].round(2).tolist(), "y1": first["y_end_m"].round(2).tolist()},
            "states": states,
        }
    sens_curves = []
    if not sens.empty:
        for h, g in sens.groupby("tree_height_m"):
            g = g.sort_values("setback_m")
            sens_curves.append({"tree_height_m": float(h), "setback_m": g["setback_m"].tolist(), "pac_loss_pct": g["pac_block_loss_pct"].round(4).tolist(),
                                "annual_loss_pct": g["annual_block_loss_pct"].round(4).tolist()})
    payload = {
        "headline": verification["headline"],
        "waterfall": verification["waterfall"],
        "blocks": _records(lay["blocks"][["block_id", "x_centre_m", "y_centre_m"]]),
        "blocks_pac": _records(df_pac.drop(columns=["terrain_description"])),
        "piles": _records(pile_summary),
        "validation": _records(df_val),
        "ts": {"t": t_all, "poa": df15.drop_duplicates("interval_start_local")["poa_meas_wm2"].round(1).tolist(), "blocks": ts_blocks,
               "default_block": str(v.groupby("block_id")["scada_dropout_strings"].sum().idxmax())},
        "scatter": {"model": v["model_dropout_strings"].astype(int).tolist(), "scada": v["scada_dropout_strings"].astype(int).tolist(),
                    "q": (1.0 - v["poa_beam"] / v["poa_total"].replace(0.0, np.nan)).round(3).fillna(1.0).tolist(),
                    "label": (v["block_id"] + " " + v["interval_start_local"]).tolist()},
        "snapshots": snap_payload,
        "canopy": canopy_coarse or {"x": [], "y": [], "z": []},
        "sensitivity": sens_curves,
    }
    (docs_dir / "data.js").write_text("window.DATA = " + json.dumps(payload, ensure_ascii=False, default=float) + ";\n", encoding="utf-8")
    (docs_dir / "index.html").write_text(DASHBOARD_HTML, encoding="utf-8")
    return payload


def coarse_canopy_for_dashboard(chm: CHMWindow, canopy: np.ndarray, fence: pd.Series, cell_m: float = 5.0) -> dict:
    """Canopy crop around the plant averaged onto a coarse grid for the dashboard heatmap."""
    sub, ext = _crop(chm, fence, canopy)
    k = max(1, int(round(cell_m / chm.pixel_size_m)))
    ny, nx = (sub.shape[0] // k) * k, (sub.shape[1] // k) * k
    z = sub[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))
    step = k * chm.pixel_size_m
    return {"x": np.round(ext[0] + (np.arange(z.shape[1]) + 0.5) * step, 1).tolist(),
            "y": np.round(ext[2] + (np.arange(z.shape[0]) + 0.5) * step, 1).tolist(),
            "z": np.round(z, 1).tolist()}
