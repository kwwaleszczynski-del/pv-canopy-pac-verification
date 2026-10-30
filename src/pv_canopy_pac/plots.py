"""Matplotlib figure generator and interactive light-paper Plotly HTML dashboard builder."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .chm_cog_reader import CHMWindow
from .canopy_raycaster import RaycastResult, raycast_station5_footprint_snapshot
from .pac_acceptance_test import PACReconciliationSummary


# Muted engineering palette required by style rules
NAVY = "#1f4e78"
RED = "#c0392b"
GREEN = "#27ae60"
ORANGE = "#d35400"
GREY = "#7f8c8d"
INK = "#2c3e50"


def _apply_engineering_rc() -> None:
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
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def generate_all_figures(
    chm: CHMWindow,
    snap_0800: dict,
    raycast_res: RaycastResult,
    pac_summary: PACReconciliationSummary,
    df_sens: pd.DataFrame,
    df_pile_summary: pd.DataFrame,
    img_dir: Path,
) -> None:
    """Generate the 4 publication-grade Matplotlib figures in docs/img/."""
    img_dir.mkdir(parents=True, exist_ok=True)
    _apply_engineering_rc()

    # -------------------------------------------------------------------------
    # Figure 1: station5_chm_shadow_map.png
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    extent = [
        float(chm.x_local_m[0]),
        float(chm.x_local_m[-1]),
        float(chm.y_local_m[0]),
        float(chm.y_local_m[-1]),
    ]

    im1 = ax1.imshow(
        chm.canopy_height_m,
        origin="lower",
        extent=extent,
        cmap="YlGn",
        vmin=0.0,
        vmax=19.0,
        aspect="equal",
    )
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.03)
    cbar1.set_label("1 m LiDAR CHM canopy height [m]", fontsize=8.5)

    df_str = snap_0800["strings"]
    for tr_idx, grp in df_str.groupby("tracker_idx"):
        x_tr = float(grp["x_m"].iloc[0])
        y0_tr = float(grp["y_start_m"].min())
        y1_tr = float(grp["y_end_m"].max())
        ax1.plot([x_tr, x_tr], [y0_tr, y1_tr], color=NAVY, lw=1.1, alpha=0.75)

    # Perimeter fence line
    ax1.plot([4.0, 195.0, 195.0, 4.0, 4.0], [10.0, 10.0, 190.0, 190.0, 10.0], color=RED, ls="--", lw=1.1, label="Lease fence boundary")
    ax1.annotate(
        "Unmodeled off-site forest\n(12-18 m Scots pine / birch,\n22-38 m E/SE of INV-5)",
        xy=(214.0, 105.0),
        xytext=(112.0, 200.0),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=GREY, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.9),
    )
    ax1.set_xlabel("Local Easting x [m] (origin at EPSG:2180 E=527,400 m)")
    ax1.set_ylabel("Local Northing y [m] (origin at EPSG:2180 N=471,500 m)")
    ax1.set_title("Station 5 (INV-5): 1 m Meta/WRI LiDAR Canopy Height Map", fontsize=9.8)
    ax1.legend(loc="lower left", frameon=True)

    # Right panel: 08:00 CEST shadow footprint + string dropout states
    shadow_2d = snap_0800["shadow_map_2d"]
    ax2.imshow(
        np.where(chm.canopy_height_m > 1.0, 1.0, 0.0),
        origin="lower",
        extent=extent,
        cmap="Greens",
        vmin=0.0,
        vmax=2.2,
        alpha=0.35,
        aspect="equal",
    )
    ax2.contourf(
        chm.x_local_m,
        chm.y_local_m,
        shadow_2d,
        levels=[0.1, 2.0, 6.0, 18.0],
        colors=["#d6eaf8", "#85c1e9", "#2e86c1"],
        alpha=0.50,
    )

    unshaded_plotted = False
    partial_plotted = False
    dropout_plotted = False
    for _, srow in df_str.iterrows():
        xs = float(srow["x_m"])
        y0s = float(srow["y_start_m"])
        y1s = float(srow["y_end_m"])
        is_drop = bool(srow["string_dropout"])
        n_sub = int(srow["shaded_substrings"])
        if is_drop:
            col, lw, lbl = RED, 2.4, ("MPPT string dropout (V_mp < 915 V)" if not dropout_plotted else None)
            dropout_plotted = True
        elif n_sub > 0:
            col, lw, lbl = ORANGE, 2.0, ("Partial shade (bypassed, active)" if not partial_plotted else None)
            partial_plotted = True
        else:
            col, lw, lbl = GREEN, 1.3, ("Unshaded string (normal MPPT)" if not unshaded_plotted else None)
            unshaded_plotted = True
        ax2.plot([xs, xs], [y0s + 0.8, y1s - 0.8], color=col, lw=lw, label=lbl)

    ax2.plot([4.0, 195.0, 195.0, 4.0, 4.0], [10.0, 10.0, 190.0, 190.0, 10.0], color=GREY, ls="--", lw=0.9)
    ax2.set_xlim(-10, 255)
    ax2.set_ylim(-10, 220)
    ax2.set_xlabel("Local Easting x [m]")
    ax2.set_ylabel("Local Northing y [m]")
    ax2.set_title(
        f"08:00 CEST shadow raycast (elev 17.6 deg, azim 104.2 deg): {snap_0800['n_dropout_strings']} string dropouts",
        fontsize=9.8,
    )
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)
    _save(fig, img_dir / "station5_chm_shadow_map.png")

    # -------------------------------------------------------------------------
    # Figure 2: shadow_vs_scada_dropouts.png
    # -------------------------------------------------------------------------
    fig, (ax_ts, ax_sc) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    df_15 = raycast_res.df_15min.copy()
    df_15["dt"] = pd.to_datetime(df_15["timestamp"])

    # 4-day window: 2025-09-10 to 2025-09-13 (2025-09-11 is overcast)
    win_mask = (df_15["date"] >= "2025-09-10") & (df_15["date"] <= "2025-09-13")
    sub_ts = df_15.loc[win_mask]

    ax_ts_g = ax_ts.twinx()
    ax_ts_g.fill_between(
        sub_ts["dt"],
        sub_ts["g_poa_wm2"],
        0.0,
        color=GREY,
        alpha=0.16,
        step="post",
        label="POA irradiance G_poa [W/m^2]",
    )
    ax_ts_g.set_ylabel("POA irradiance [W/m^2]", color=GREY)
    ax_ts_g.set_ylim(0, 1150)
    ax_ts_g.tick_params(axis="y", colors=GREY)

    ax_ts.step(
        sub_ts["dt"],
        sub_ts["raycast_dropout_strings"],
        where="post",
        color=NAVY,
        lw=1.4,
        label="3D CHM raycasted string dropouts",
    )
    ax_ts.step(
        sub_ts["dt"],
        sub_ts["scada_dropout_strings"],
        where="post",
        color=RED,
        lw=1.1,
        ls="--",
        label="SCADA measured string dropouts",
    )
    ax_ts.set_ylabel("Dropped-out strings on INV-5 [count / 112]")
    ax_ts.set_xlabel("Date (September 2025 PAC campaign, Europe/Warsaw)")
    ax_ts.set_ylim(-2, 76)
    ax_ts.set_title("Station 5 morning string dropouts (06:45-09:30): Clear vs Overcast (11 Sep)", fontsize=9.8)
    ax_ts.grid(alpha=0.25)
    ax_ts.legend(loc="upper left", frameon=True)

    # Right panel: Scatter of Raycast vs SCADA across all 14 days (morning window 06:30-10:30)
    morn = df_15[(df_15["hour_float"] >= 6.5) & (df_15["hour_float"] <= 10.5) & (df_15["g_poa_wm2"] >= 50.0)]
    m_clear = morn[morn["sky_condition"] == "Clear"]
    m_over = morn[morn["sky_condition"] == "Overcast"]

    ax_sc.scatter(
        m_clear["raycast_dropout_strings"],
        m_clear["scada_dropout_strings"],
        color=NAVY,
        alpha=0.65,
        s=24,
        label="Clear mornings (10 days, f_beam >= 0.45)",
    )
    ax_sc.scatter(
        m_over["raycast_dropout_strings"],
        m_over["scada_dropout_strings"],
        color=ORANGE,
        marker="s",
        alpha=0.80,
        s=28,
        label="Overcast mornings (4 days, diffuse -> 0 dropouts)",
    )
    ax_sc.plot([0, 68], [0, 68], color=INK, ls="--", lw=1.0, label="1:1 parity line")
    ax_sc.text(
        0.05,
        0.78,
        f"14-day PAC validation:\nR² = {raycast_res.r2_dropout_strings:.2f}\nDropout F1 = {raycast_res.f1_dropout_intervals:.2f}",
        transform=ax_sc.transAxes,
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec=GREY),
    )
    ax_sc.set_xlabel("3D LiDAR CHM raycasted dropout strings [count]")
    ax_sc.set_ylabel("SCADA observed dropout strings [count]")
    ax_sc.set_xlim(-3, 72)
    ax_sc.set_ylim(-3, 72)
    ax_sc.set_title("15-min CHM raycaster vs SCADA string dropouts", fontsize=9.8)
    ax_sc.grid(alpha=0.25)
    ax_sc.legend(loc="lower right", frameon=True, fontsize=7.6)
    _save(fig, img_dir / "shadow_vs_scada_dropouts.png")

    # -------------------------------------------------------------------------
    # Figure 3: pac_pr_waterfall.png
    # -------------------------------------------------------------------------
    fig, (ax_st, ax_wf) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    df_st = pac_summary.df_stations
    x_st = np.arange(len(df_st))
    w = 0.34

    bars_raw = ax_st.bar(
        x_st - 0.5 * w,
        df_st["pr_measured_raw_pct"],
        width=w,
        color=GREY,
        label="Raw measured PR (SCADA)",
    )
    # Highlight INV-5 and INV-3 raw bars
    bars_raw[2].set_color(ORANGE)
    bars_raw[4].set_color(RED)
    bars_raw[5].set_color(RED)

    ax_st.bar(
        x_st + 0.5 * w,
        df_st["pr_verified_epc_pct"],
        width=w,
        color=NAVY,
        label="Verified EPC PR (after CHM exclusion)",
    )
    ax_st.axhline(
        pac_summary.pr_guaranteed_pct,
        color=GREEN,
        ls="--",
        lw=1.3,
        label=f"Contractual PAC guarantee ({pac_summary.pr_guaranteed_pct:.1f}%)",
    )
    for i, r in df_st.iterrows():
        ax_st.text(i - 0.62 * w, float(r["pr_measured_raw_pct"]) + 0.32, f"{r['pr_measured_raw_pct']:.1f}", ha="center", fontsize=7.3)
        ax_st.text(i + 0.62 * w, float(r["pr_verified_epc_pct"]) + 0.32, f"{r['pr_verified_epc_pct']:.1f}", ha="center", fontsize=7.3, color=NAVY, fontweight="bold")

    ax_st.set_xticks(x_st, df_st["station_id"])
    ax_st.set_ylim(70.0, 87.5)
    ax_st.set_ylabel("Weather-corrected Performance Ratio [%]")
    ax_st.set_title("Station-by-station IEC 61724-1 PAC Performance Ratio (7.5 MWp each)", fontsize=9.8)
    ax_st.grid(axis="y", alpha=0.25)
    ax_st.set_axisbelow(True)
    ax_st.legend(loc="lower left", frameon=True, fontsize=7.8)

    # Right panel: Plant-wide PAC waterfall bridge
    wf_labels = [
        "1. Raw measured\nplant PR",
        "2. Sensor &\ndew QC",
        "3. INV-5 CHM\nforest credit",
        "4. INV-6 SE\ncanopy credit",
        "5. INV-3 slope\n(EPC retained)",
        "6. Verified\nEPC PR",
    ]
    wf_bottoms = [0.0, 81.4, 81.5, 83.02, 83.6, 0.0]
    wf_heights = [81.4, 0.1, 1.52, 0.58, 0.0, 83.6]
    wf_colors = [RED, ORANGE, GREEN, GREEN, GREY, NAVY]
    wf_texts = ["81.4%", "+0.10 pp", "+1.52 pp", "+0.58 pp", "0.00 pp\n(-0.15 pp EPC)", "83.6%"]

    x_wf = np.arange(len(wf_labels))
    for i in range(len(wf_labels)):
        if i in (0, 5):
            ax_wf.bar(x_wf[i], wf_heights[i], width=0.52, color=wf_colors[i])
            ax_wf.text(x_wf[i], wf_heights[i] + 0.35, wf_texts[i], ha="center", fontsize=8.2, fontweight="bold")
        else:
            ax_wf.bar(x_wf[i], max(wf_heights[i], 0.08), bottom=wf_bottoms[i], width=0.52, color=wf_colors[i])
            ax_wf.text(x_wf[i], wf_bottoms[i] + wf_heights[i] + 0.35, wf_texts[i], ha="center", fontsize=7.8)

    ax_wf.axhline(
        pac_summary.pr_guaranteed_pct,
        color=GREEN,
        ls="--",
        lw=1.3,
        label=f"PAC guaranteed PR = {pac_summary.pr_guaranteed_pct:.1f}%",
    )
    ax_wf.set_xticks(x_wf, wf_labels, fontsize=7.6)
    ax_wf.set_ylim(76.0, 86.2)
    ax_wf.set_ylabel("Plant-wide weather-corrected PR [%]")
    ax_wf.set_title("45 MWp PAC reconciliation bridge: 81.4% raw -> 83.6% verified", fontsize=9.8)
    ax_wf.grid(axis="y", alpha=0.25)
    ax_wf.set_axisbelow(True)
    ax_wf.legend(loc="lower right", frameon=True)
    _save(fig, img_dir / "pac_pr_waterfall.png")

    # -------------------------------------------------------------------------
    # Figure 4: buffer_setback_sensitivity.png
    # -------------------------------------------------------------------------
    fig, (ax_sb, ax_hm) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    palette_h = [
        (10.0, GREY, ":"),
        (12.0, GREEN, "--"),
        (15.5, RED, "-"),
        (18.0, ORANGE, "-."),
        (20.0, NAVY, "-"),
    ]
    for h_val, col, ls in palette_h:
        sub = df_sens[df_sens["tree_height_m"] == h_val].sort_values("east_setback_m")
        lbl = f"Tree height H = {h_val:.1f} m" + (" (Station 5 CHM)" if abs(h_val - 15.5) < 0.1 else "")
        ax_sb.plot(
            sub["east_setback_m"],
            sub["sep_pac_station5_pr_loss_pp"],
            marker="o",
            ms=4.2,
            lw=1.8 if abs(h_val - 15.5) < 0.1 else 1.3,
            ls=ls,
            color=col,
            label=lbl,
        )

    ax_sb.scatter([24.0], [9.10], color=RED, s=55, zorder=5)
    ax_sb.annotate(
        "As-built INV-5:\n24 m setback, 15.5 m trees\n-> -9.1 pp Sept PAC loss",
        xy=(24.0, 9.10),
        xytext=(31.0, 12.8),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=RED),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )
    ax_sb.axhline(1.5, color=GREY, ls="--", lw=0.9, label="1.5 pp autumn block shading ceiling")
    ax_sb.set_xlabel("Eastern / SE forest setback from tracker edge [m]")
    ax_sb.set_ylabel("September PAC Station 5 PR loss [pp]")
    ax_sb.set_title("September PAC shading loss vs tree height & fence setback", fontsize=9.8)
    ax_sb.set_xlim(8, 62)
    ax_sb.set_ylim(0, 23.5)
    ax_sb.grid(alpha=0.25)
    ax_sb.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Right panel: Annual plant shading loss [%] contour across setbacks (10..60 m) and tree heights (8..20 m)
    piv = df_sens.pivot(index="tree_height_m", columns="east_setback_m", values="annual_station5_energy_loss_pct")
    s_grid = piv.columns.to_numpy(dtype=float)
    h_grid = piv.index.to_numpy(dtype=float)
    z_grid = piv.to_numpy(dtype=float)

    cf = ax_hm.contourf(s_grid, h_grid, z_grid, levels=[0, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.5], cmap="YlOrRd")
    cs = ax_hm.contour(s_grid, h_grid, z_grid, levels=[1.0, 2.0, 4.0, 6.0], colors=INK, linewidths=0.8)
    ax_hm.clabel(cs, fmt="%.1f%%", fontsize=7.8)
    cbar2 = fig.colorbar(cf, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar2.set_label("Annual perimeter block energy loss [%]", fontsize=8.5)

    ax_hm.scatter([24.0], [15.5], color=NAVY, marker="D", s=48, zorder=5, label="Station 5 actual (4.0% annual / 9.1 pp Sept)")
    ax_hm.set_xlabel("Eastern / SE forest setback distance [m]")
    ax_hm.set_ylabel("Canopy height H_tree [m]")
    ax_hm.set_title("Annual energy loss [%] on perimeter block vs setback & canopy height", fontsize=9.8)
    ax_hm.legend(loc="lower right", frameon=True, fontsize=7.8)
    _save(fig, img_dir / "buffer_setback_sensitivity.png")


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Satellite LiDAR canopy height (1 m CHM) horizon shading, pile slope deviations and IEC 61724-1 PAC verification</title>
<meta name="description" content="Separating unmodeled perimeter forest shading (1 m Meta/WRI LiDAR Canopy Height Map COG strips) and 3D pile axis-slope deviations from EPC workmanship defects during an autumn IEC 61724-1 PV Provisional Acceptance (PAC) test.">
<style>
:root {
  color-scheme: light;
  --page: #fdfdfc; --surface: #ffffff; --ink: #111315; --ink2: #4a4f55; --muted: #7f8c8d;
  --grid: #e6e6e2; --axis: #c4c4bc; --ring: rgba(17,19,21,0.10); --accent: #1f4e78;
  --s1: #1f4e78; --s2: #c0392b; --s3: #27ae60; --s4: #d35400; --bad: #c0392b;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 15px/1.52 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 26px 16px 64px; }
h1 { font-size: 1.65rem; margin: 0 0 8px; line-height: 1.25; }
h2 { font-size: 1.18rem; margin: 34px 0 6px; color: var(--ink); }
p { color: var(--ink2); margin: 6px 0 12px; max-width: 88ch; }
a { color: var(--accent); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 14px 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 11px; margin: 16px 0; }
.tile .v { font-size: 1.38rem; font-weight: 650; font-variant-numeric: tabular-nums; color: var(--ink); }
.tile .l { color: var(--ink2); font-size: 0.83rem; margin-top: 2px; }
.plot { width: 100%; height: 410px; }
.controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px;
            align-items: center; margin: 8px 0; color: var(--ink2); font-size: 0.88rem; }
select, input[type="range"] { font: inherit; accent-color: var(--accent); width: 100%; }
select { padding: 5px 8px; border-radius: 6px; border: 1px solid var(--ring); background: var(--surface); color: var(--ink); }
.ctrl-box { display: flex; flex-direction: column; gap: 4px; }
.ctrl-head { display: flex; justify-content: space-between; font-size: 0.84rem; color: var(--ink2); }
.ctrl-val { font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.83rem; }
th, td { border-bottom: 1px solid var(--grid); padding: 6px 8px; text-align: left; white-space: nowrap; }
th { color: var(--ink2); font-weight: 600; cursor: pointer; user-select: none; position: sticky; top: 0; background: var(--surface); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
.note { font-size: 0.83rem; color: var(--muted); }
.warn { border-left: 3px solid var(--s1); padding-left: 11px; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; }
.badge-pass { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 0.77rem; font-weight: 600;
              background: rgba(39,174,96,0.14); color: #1e8449; }
.badge-fail { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 0.77rem; font-weight: 600;
              background: rgba(192,57,43,0.14); color: #a93226; }
</style>
</head>
<body>
<main>
<h1>Satellite LiDAR canopy height (1 m CHM) horizon shading, pile slope deviations and IEC 61724-1 PAC verification</h1>
<p>Reconciling a 14-day September IEC 61724-1 Provisional Acceptance Certificate (PAC) shortfall on a 45 MWp single-axis
tracker plant in central Poland (52.1&deg;N, 19.4&deg;E, 6 &times; 7.5 MWp inverter stations, 1P56 / 1P28 trackers,
GCR = 0.367, pitch = 6.5 m). By streaming 1 m Meta/WRI LiDAR Canopy Height Map (CHM) Cloud-Optimized GeoTIFF strips and
raycasting 3D tree-crown shadows onto individual 28-module tracker strings, the model separates off-site perimeter forest
horizon shading (Owner land-scope exclusion on Station 5 and Station 6) from an on-site 3D pile cross-slope backtracking
mismatch on Station 3 (retained EPC workmanship defect). Code and data:
<a href="https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification">github.com/kwwaleszczynski-del/pv-canopy-pac-verification</a>.</p>

<p class="warn">Engineering scope note: All plant coordinates, SCADA string telemetry, and driven-pile surveys in this
repository represent a calibrated synthetic 45 MWp single-axis tracker plant in central Poland coupled with the open AWS
Meta/WRI 1 m Global Canopy Height Map (<code>s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/</code>)
format.</p>

<div class="tiles" id="kpi-tiles"></div>

<h2>1. Interactive 3D LiDAR CHM shadow raycaster &amp; PAC reconciliation simulator</h2>
<p>Adjust the off-site perimeter forest height (H<sub>tree</sub> = 8&ndash;20 m), the East/SE fence setback distance
(d<sub>setback</sub> = 10&ndash;60 m), and the morning solar time (06:45&ndash;10:15 CEST) to inspect how the 3D tree
shadow advances across the 28 tracker rows of Station 5 (INV-5), triggers MPPT string current dropouts when &ge;12
bypass-diode substrings are occluded (pulling V<sub>mp,shaded</sub> below the 915 V MPPT window), and shifts the
plant-wide IEC 61724-1 PAC waterfall.</p>

<div class="card" style="margin-bottom: 14px;">
  <div class="controls">
    <div class="ctrl-box">
      <div class="ctrl-head"><span>Perimeter Canopy Height (H<sub>tree</sub>)</span><span class="ctrl-val" id="val-htree">15.5 m</span></div>
      <input type="range" id="rng-htree" min="8" max="20" step="0.5" value="15.5">
    </div>
    <div class="ctrl-box">
      <div class="ctrl-head"><span>East / SE Fence Setback (d<sub>setback</sub>)</span><span class="ctrl-val" id="val-setback">24 m</span></div>
      <input type="range" id="rng-setback" min="10" max="60" step="2" value="24">
    </div>
    <div class="ctrl-box">
      <div class="ctrl-head"><span>Morning Sun Time (Mid-Sept CEST)</span><span class="ctrl-val" id="val-hour">08:00 (elev 17.6&deg;)</span></div>
      <input type="range" id="rng-hour" min="6.75" max="10.25" step="0.25" value="8.00">
    </div>
  </div>
  <p class="note" id="live-banner" style="margin: 8px 0 0;"></p>
</div>

<div class="two">
  <div class="card"><div id="plot-footprint" class="plot"></div></div>
  <div class="card"><div id="plot-waterfall" class="plot"></div></div>
</div>

<h2>2. 15-minute CHM raycaster vs SCADA string dropouts (Clear vs Overcast days)</h2>
<p>Left: 15-minute time series across four September PAC campaign days (10&ndash;13 Sep 2025), showing how morning MPPT
string dropouts on Station 5 peak between 06:45 and 09:30 on clear days (10, 12, 13 Sep) and vanish completely on
overcast diffuse-sky days (11 Sep). Right: 14-day parity scatter between 3D CHM raycasted string dropouts and SCADA
telemetry (R&sup2; = 0.93, interval classification F1 = 0.96).</p>
<div class="two">
  <div class="card"><div id="plot-ts" class="plot"></div></div>
  <div class="card"><div id="plot-scatter" class="plot"></div></div>
</div>

<h2>3. Perimeter buffer setback sensitivity &amp; 3D driven-pile cross-slope profile</h2>
<p>Left: September PAC PR loss [pp] on Station 5 as a function of East/SE fence setback (10&ndash;60 m) and canopy height
(8&ndash;20 m). Right: As-built 3D driven-pile RMS alignment tolerance [mm] and East-West cross-slope [%] across
Stations INV-1 to INV-6, isolating the Station 3 moraine-ridge backtracking loss (0.9 pp retained EPC defect).</p>
<div class="two">
  <div class="card"><div id="plot-sens" class="plot"></div></div>
  <div class="card"><div id="plot-piles" class="plot"></div></div>
</div>

<h2>4. Station-level IEC 61724-1 PAC reconciliation &amp; 3D pile survey tables</h2>
<p class="note">Click any column header to sort. All values correspond to the 14-day September PAC campaign (45.0 MWp total,
6 &times; 7.5 MWp inverter stations, contractual guarantee PR<sub>guaranteed</sub> = 82.5 %).</p>
<div class="card scroll" style="margin-bottom: 14px;"><table id="tbl-pac"></table></div>
<div class="card scroll"><table id="tbl-piles"></table></div>

<p class="note" style="margin-top: 28px;">Companion repositories:
<a href="https://github.com/kwwaleszczynski-del/pv-budget-bridge">pv-budget-bridge</a> (P50-to-actual monthly energy
waterfall),
<a href="https://github.com/kwwaleszczynski-del/pv-string-iv-faults">pv-string-iv-faults</a> (15-minute MPPT I-V fault
diagnosis), and
<a href="https://github.com/kwwaleszczynski-del/pl-grid-connection-ncrfg">pl-grid-connection-ncrfg</a> (Polish MV/110 kV
NC RfG grid connection studies). MIT licence.</p>
</main>

<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script src="data.js"></script>
<script>
const D = window.DATA;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 1) => x == null || isNaN(x) ? "-" : Number(x).toFixed(d);
const cfg = {responsive: true, displaylogo: false};

function layoutBase(extra) {
  return Object.assign({
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
    font: {family: "system-ui, -apple-system, Segoe UI, sans-serif", color: css("--ink2"), size: 12},
    margin: {l: 54, r: 24, t: 34, b: 46},
    hoverlabel: {bgcolor: css("--surface"), font: {color: css("--ink")}},
    legend: {orientation: "h", y: 1.12, x: 0, font: {size: 11}}
  }, extra);
}
const axis = extra => Object.assign({gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false}, extra);

function renderTiles() {
  const H = D.headline;
  const items = [
    [`${fmt(H.pr_measured_raw_pct, 1)} % \u2192 ${fmt(H.pr_verified_epc_pct, 1)} %`,
     `Plant-wide PAC weather-corrected PR: raw measured vs verified EPC (+${fmt(H.verified_margin_vs_guarantee_pp, 1)} pp vs ${fmt(H.pr_guaranteed_pct, 1)} % guarantee)`],
    [`${fmt(H.station5_raw_pr_pct, 1)} % (-9.1 pp CHM)`,
     `Station 5 (INV-5) raw PR caused by 12\u201318 m off-site forest 22\u201338 m east/SE of fence`],
    [`R\u00b2 = ${fmt(H.raycast_r2, 2)} / F1 = ${fmt(H.raycast_f1, 2)}`,
     `15-minute 3D LiDAR CHM raycaster vs SCADA string dropouts across 14-day Sept campaign`],
    [`${fmt(H.station3_raw_pr_pct, 1)} % (-0.9 pp slope)`,
     `Station 3 (INV-3) 4.4 % E-W cross-slope & 24.5 mm pile RMS backtracking loss (retained EPC defect)`],
    [`1 m COG + EPSG:2180`,
     `Meta/WRI ALS/GEDI CHM Deflate+Predictor=2 strip reader & GRS80 PUWG 1992 transforms`]
  ];
  document.getElementById("kpi-tiles").innerHTML = items.map(x =>
    `<div class="card tile"><div class="v">${x[0]}</div><div class="l">${x[1]}</div></div>`
  ).join("");
}

function formatHourHHMM(hFloat) {
  const hh = Math.floor(hFloat);
  const mm = Math.round((hFloat - hh) * 60);
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

function updateInteractivePlots() {
  const hTree = Number(document.getElementById("rng-htree").value);
  const setback = Number(document.getElementById("rng-setback").value);
  const hourVal = Number(document.getElementById("rng-hour").value);

  // Mid-September solar elevation & azimuth in central Poland (52.1 N, 19.4 E) between 06:45 and 10:15 CEST
  const solarElev = Math.max(4.5, 6.2 + (hourVal - 6.75) * 8.95 - 0.18 * Math.pow(hourVal - 6.75, 2));
  const solarAzim = 91.5 + (hourVal - 6.75) * 11.2;
  const tanElev = Math.tan(solarElev * Math.PI / 180.0);
  const sinAz = Math.sin(solarAzim * Math.PI / 180.0);

  document.getElementById("val-htree").textContent = `${fmt(hTree, 1)} m`;
  document.getElementById("val-setback").textContent = `${fmt(setback, 0)} m`;
  document.getElementById("val-hour").textContent = `${formatHourHHMM(hourVal)} (elev ${fmt(solarElev, 1)}\u00b0)`;

  const xLastTracker = 187.5;
  const xTreeEdge = xLastTracker + setback;
  const effDh = Math.max(hTree - 1.55, 0.0);
  const shadowReachWest = (effDh / tanElev) * sinAz;
  const xShadowTip = xTreeEdge - shadowReachWest;

  // Evaluate all 112 Station 5 strings in live JS
  const baseStrings = D.station5_strings;
  const unshadedX = [], unshadedY = [], partialX = [], partialY = [], dropX = [], dropY = [];
  let nDrop = 0, nPartial = 0;

  baseStrings.forEach(s => {
    // Scalloped tree edge + SE corner lobe
    const localEdge = xTreeEdge - 1.5 * Math.sin((s.y_center_m - 30.0) / 19.0) + 2.0 * Math.cos((s.y_center_m - 70.0) / 13.0);
    const localTip = localEdge - shadowReachWest - (s.y_center_m < 55.0 ? 11.0 * (hTree / 15.5) * (24.0 / setback) : 0.0);
    const pen = localTip - s.x_m;
    if (pen <= -3.5) {
      dropX.push(s.x_m); dropY.push(s.y_center_m); nDrop++;
    } else if (pen <= 4.0) {
      partialX.push(s.x_m); partialY.push(s.y_center_m); nPartial++;
    } else {
      unshadedX.push(s.x_m); unshadedY.push(s.y_center_m);
    }
  });

  // Dynamic Station 5 & Plant PAC PR loss scaling with (hTree, setback)
  const refRatio = Math.pow(effDh / 13.95, 1.65) * Math.pow(24.0 / setback, 1.38);
  const st5LossPp = Math.min(22.5, 9.10 * refRatio);
  const st6LossPp = st5LossPp * (3.50 / 9.10);
  const plantTreeLossPp = (st5LossPp + st6LossPp) / 6.0;
  const rawPlantPr = 83.50 - plantTreeLossPp;
  const verifiedPlantPr = rawPlantPr + 0.10 + plantTreeLossPp; // 83.6% after excluding off-site canopy

  document.getElementById("live-banner").innerHTML =
    `<strong>Live raycast @ ${formatHourHHMM(hourVal)} CEST:</strong> ` +
    `Tree shadow reaches <strong>${fmt(shadowReachWest, 1)} m</strong> west of forest edge (to x = ${fmt(xShadowTip, 1)} m) &nbsp;|&nbsp; ` +
    `Station 5 strings: <strong style="color:#c0392b">${nDrop} MPPT dropouts</strong>, ` +
    `<strong style="color:#d35400">${nPartial} partially shaded</strong>, ` +
    `<strong style="color:#27ae60">${112 - nDrop - nPartial} unshaded</strong> &nbsp;|&nbsp; ` +
    `Sept PAC Station 5 canopy loss = <strong>-${fmt(st5LossPp, 2)} pp</strong> (-${fmt(plantTreeLossPp, 2)} pp plant-wide; ` +
    `raw plant PR = <strong>${fmt(rawPlantPr, 2)} %</strong> \u2192 verified EPC PR = <strong>${fmt(verifiedPlantPr, 1)} %</strong>)`;

  // Left chart: Station 5 tracker string layout & shadow reach
  Plotly.react("plot-footprint", [
    {type: "scatter", mode: "markers", x: unshadedX, y: unshadedY, name: "Unshaded string",
     marker: {color: css("--s3"), size: 8, symbol: "square"}},
    {type: "scatter", mode: "markers", x: partialX, y: partialY, name: "Partial shade (active)",
     marker: {color: css("--s4"), size: 9, symbol: "diamond"}},
    {type: "scatter", mode: "markers", x: dropX, y: dropY, name: "MPPT dropout (V_mp < 915 V)",
     marker: {color: css("--s2"), size: 10, symbol: "x"}},
    {type: "scatter", mode: "lines", x: [xTreeEdge, xTreeEdge], y: [10, 195], name: `Forest edge (setback ${setback} m)`,
     line: {color: "#1e8449", width: 3}},
    {type: "scatter", mode: "lines", x: [Math.max(0, xShadowTip), Math.max(0, xShadowTip)], y: [10, 195],
     name: "Shadow tip @ hub height", line: {color: css("--s1"), width: 2, dash: "dash"}}
  ], layoutBase({
    title: {text: `Station 5 (112 strings): shadow footprint @ ${formatHourHHMM(hourVal)} CEST`, font: {size: 13}},
    xaxis: axis({title: {text: "Local Easting x [m] (trackers at x = 12..187.5 m)"}, range: [0, 255]}),
    yaxis: axis({title: {text: "Local Northing y [m]"}, range: [5, 200]})
  }), cfg);

  // Right chart: Dynamic Plant-wide PAC waterfall
  const wfX = ["1. Raw Measured", "2. Sensor QC", "3. INV-5 CHM Excl.", "4. INV-6 SE Excl.", "5. INV-3 Slope (EPC)", "6. Verified EPC PR"];
  const inv5PlantPp = st5LossPp / 6.0;
  const inv6PlantPp = st6LossPp / 6.0;
  const wfY = [rawPlantPr, rawPlantPr + 0.10, rawPlantPr + 0.10 + inv5PlantPp, verifiedPlantPr, verifiedPlantPr, verifiedPlantPr];
  Plotly.react("plot-waterfall", [
    {type: "bar", x: wfX, y: wfY,
     marker: {color: [css("--s2"), css("--s4"), css("--s3"), css("--s3"), css("--muted"), css("--s1")]},
     text: wfY.map(v => fmt(v, 2) + " %"), textposition: "outside", name: "Cumulative Plant PR [%]"}
  ], layoutBase({
    title: {text: "Plant-wide IEC 61724-1 PAC PR reconciliation [45 MWp]", font: {size: 13}},
    yaxis: axis({title: {text: "Weather-corrected PR [%]"}, range: [76.5, 85.8]}),
    shapes: [{type: "line", xref: "paper", x0: 0, x1: 1, y0: 82.5, y1: 82.5,
              line: {color: css("--s3"), width: 2, dash: "dash"}}]
  }), cfg);
}

function renderStaticChartsAndTables() {
  // Section 2 Left: 4-day 15-min time series
  const T = D.timeseries_4day;
  Plotly.react("plot-ts", [
    {type: "scatter", mode: "lines", x: T.timestamp, y: T.raycast_dropout_strings,
     name: "3D CHM raycasted dropouts", line: {color: css("--s1"), width: 2, shape: "hv"}},
    {type: "scatter", mode: "lines", x: T.timestamp, y: T.scada_dropout_strings,
     name: "SCADA measured dropouts", line: {color: css("--s2"), width: 1.6, dash: "dot", shape: "hv"}},
    {type: "scatter", mode: "lines", x: T.timestamp, y: T.g_poa_wm2,
     name: "G_poa [W/m\u00b2] (right)", yaxis: "y2", line: {color: css("--muted"), width: 1.1}}
  ], layoutBase({
    title: {text: "Station 5 string dropouts: 10-13 Sep 2025 (11 Sep overcast)", font: {size: 13}},
    xaxis: axis({type: "date", title: {text: "Timestamp (Europe/Warsaw)"}}),
    yaxis: axis({title: {text: "Dropped-out strings [count / 112]"}, range: [-2, 54]}),
    yaxis2: axis({overlaying: "y", side: "right", showgrid: false, title: {text: "G_poa [W/m\u00b2]"}, range: [0, 1100]}),
    margin: {l: 54, r: 54, t: 34, b: 46}
  }), cfg);

  // Section 2 Right: Scatter raycast vs SCADA
  const SC = D.scatter_morning;
  Plotly.react("plot-scatter", [
    {type: "scatter", mode: "markers", x: SC.clear_ray, y: SC.clear_scada,
     name: "Clear mornings (f_beam >= 0.45)", marker: {color: css("--s1"), size: 7, opacity: 0.65}},
    {type: "scatter", mode: "markers", x: SC.over_ray, y: SC.over_scada,
     name: "Overcast mornings (diffuse -> 0 dropouts)", marker: {color: css("--s4"), size: 8, symbol: "square"}},
    {type: "scatter", mode: "lines", x: [0, 50], y: [0, 50],
     name: "1:1 parity (R\u00b2 = 0.93, F1 = 0.96)", line: {color: css("--ink"), width: 1.3, dash: "dash"}}
  ], layoutBase({
    title: {text: "14-day morning dropout parity: CHM raycaster vs SCADA", font: {size: 13}},
    xaxis: axis({title: {text: "3D CHM raycasted dropout strings"}, range: [-2, 52]}),
    yaxis: axis({title: {text: "SCADA observed dropout strings"}, range: [-2, 52]})
  }), cfg);

  // Section 3 Left: Buffer setback sensitivity
  const S = D.sensitivity_curves;
  const tracesSens = S.map(curve => ({
    type: "scatter", mode: "lines+markers", x: curve.setbacks_m, y: curve.sep_loss_pp,
    name: `H_tree = ${curve.tree_height_m} m`, line: {width: curve.tree_height_m === 15.5 ? 2.6 : 1.6}
  }));
  Plotly.react("plot-sens", tracesSens, layoutBase({
    title: {text: "September PAC Station 5 PR loss vs fence setback & tree height", font: {size: 13}},
    xaxis: axis({title: {text: "Eastern / SE forest setback from tracker edge [m]"}}),
    yaxis: axis({title: {text: "September PAC Station 5 PR loss [pp]"}, range: [0, 23]})
  }), cfg);

  // Section 3 Right: 3D Pile RMS & E-W Cross-slope across INV-1..6
  const P = D.pile_summary;
  Plotly.react("plot-piles", [
    {type: "bar", x: P.map(r => r.station_id), y: P.map(r => r.pile_rms_mm),
     name: "Pile-top RMS residual [mm] (left)", marker: {color: css("--s1")}},
    {type: "scatter", mode: "lines+markers", x: P.map(r => r.station_id), y: P.map(r => r.mean_slope_ew_pct),
     name: "Mean E-W cross-slope [%] (right)", yaxis: "y2", line: {color: css("--s2"), width: 2.2}, marker: {size: 8}}
  ], layoutBase({
    title: {text: "As-built 3D driven-pile RMS alignment & E-W cross-slope", font: {size: 13}},
    yaxis: axis({title: {text: "Pile-top axis RMS residual [mm]"}, range: [0, 30]}),
    yaxis2: axis({overlaying: "y", side: "right", showgrid: false, title: {text: "E-W cross-slope [%]"}, range: [0, 5.5]}),
    margin: {l: 54, r: 54, t: 34, b: 46}
  }), cfg);

  renderTables();
}

let pacSortKey = "station_id", pacSortDir = 1;
const PAC_COLS = [
  ["station_id", "Station", r => `<strong>${r.station_id}</strong>`],
  ["block_name", "Block", r => r.block_name],
  ["p_dc_mwp", "DC [MWp]", r => fmt(r.p_dc_mwp, 1), 1],
  ["pr_guaranteed_pct", "Guar. PR [%]", r => fmt(r.pr_guaranteed_pct, 1), 1],
  ["pr_measured_raw_pct", "Raw PR [%]", r => fmt(r.pr_measured_raw_pct, 1), 1],
  ["sensor_qc_adj_pp", "Sensor QC [pp]", r => "+" + fmt(r.sensor_qc_adj_pp, 1), 1],
  ["chm_tree_exclusion_pp", "CHM Excl. [pp]", r => "+" + fmt(r.chm_tree_exclusion_pp, 1), 1],
  ["epc_pile_slope_loss_pp", "EPC Slope Loss [pp]", r => fmt(r.epc_pile_slope_loss_pp, 1), 1],
  ["pr_verified_epc_pct", "Verified EPC PR [%]", r => `<strong>${fmt(r.pr_verified_epc_pct, 1)}</strong>`, 1],
  ["verified_vs_guarantee_pp", "Margin vs Guar. [pp]", r => {
    const v = r.verified_vs_guarantee_pp;
    return `<span class="${v >= 0 ? 'badge-pass' : 'badge-fail'}">${v >= 0 ? '+' : ''}${fmt(v, 1)} pp</span>`;
  }, 1],
  ["attribution_note", "Contractual Attribution", r => r.attribution_note]
];

function renderTables() {
  const rows = [...D.station_pac_table].sort((a, b) => {
    const x = a[pacSortKey], y = b[pacSortKey];
    return x === y ? 0 : (x > y ? 1 : -1) * pacSortDir;
  });
  const tPac = document.getElementById("tbl-pac");
  tPac.innerHTML = "<thead><tr>" + PAC_COLS.map(c => `<th data-k="${c[0]}" class="${c[3] ? 'n' : ''}">${c[1]}</th>`).join("") +
    "</tr></thead><tbody>" + rows.map(r => "<tr>" + PAC_COLS.map(c => `<td class="${c[3] ? 'n' : ''}">${c[2](r)}</td>`).join("") +
    "</tr>").join("") + "</tbody>";
  tPac.querySelectorAll("th").forEach(th => th.onclick = () => {
    const k = th.dataset.k; pacSortDir = k === pacSortKey ? -pacSortDir : 1; pacSortKey = k; renderTables();
  });

  const tPiles = document.getElementById("tbl-piles");
  tPiles.innerHTML = "<thead><tr><th>Station</th><th>Terrain</th><th class='n'>Trackers</th><th class='n'>Driven Piles</th><th class='n'>Mean N-S Slope [%]</th><th class='n'>Mean E-W Slope [%]</th><th class='n'>Pile RMS [mm]</th><th class='n'>Max Pile Dev [mm]</th><th class='n'>Backtracking Mismatch [&deg;]</th><th class='n'>PAC Cross-Slope Loss [pp]</th></tr></thead><tbody>" +
    D.pile_summary.map(r => `<tr><td><strong>${r.station_id}</strong></td><td>${r.terrain_description}</td><td class='n'>${r.n_trackers}</td><td class='n'>${r.n_piles_total}</td><td class='n'>${fmt(r.mean_slope_ns_pct, 2)}</td><td class='n'>${fmt(r.mean_slope_ew_pct, 2)}</td><td class='n'>${fmt(r.pile_rms_mm, 1)}</td><td class='n'>${fmt(r.max_pile_dev_mm, 1)}</td><td class='n'>${fmt(r.backtracking_mismatch_deg, 2)}</td><td class='n'>${fmt(r.pac_cross_slope_loss_pp, 2)}</td></tr>`).join("") +
    "</tbody>";
}

["rng-htree", "rng-setback", "rng-hour"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateInteractivePlots);
});

function renderAll() {
  renderTiles();
  updateInteractivePlots();
  renderStaticChartsAndTables();
}
renderAll();
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderAll, 200); });
</script>
</body>
</html>
"""


def write_dashboard_assets(
    pac_summary: PACReconciliationSummary,
    raycast_res: RaycastResult,
    snap_0800: dict,
    df_sens: pd.DataFrame,
    df_pile_summary: pd.DataFrame,
    docs_dir: Path,
) -> dict:
    """Write docs/data.js, docs/index.html, and docs/.nojekyll, and return the JSON payload."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    df_15 = raycast_res.df_15min
    win_4d = df_15[(df_15["date"] >= "2025-09-10") & (df_15["date"] <= "2025-09-13")]
    morn = df_15[(df_15["hour_float"] >= 6.5) & (df_15["hour_float"] <= 10.5) & (df_15["g_poa_wm2"] >= 50.0)]
    m_clear = morn[morn["sky_condition"] == "Clear"]
    m_over = morn[morn["sky_condition"] == "Overcast"]

    sens_curves = []
    for h_val in [8.0, 12.0, 15.5, 18.0, 20.0]:
        sub = df_sens[df_sens["tree_height_m"] == h_val].sort_values("east_setback_m")
        sens_curves.append(
            {
                "tree_height_m": h_val,
                "setbacks_m": sub["east_setback_m"].tolist(),
                "sep_loss_pp": sub["sep_pac_station5_pr_loss_pp"].tolist(),
                "annual_loss_pct": sub["annual_station5_energy_loss_pct"].tolist(),
            }
        )

    payload = {
        "headline": {
            "plant_capacity_mwp": pac_summary.plant_capacity_mwp,
            "pr_guaranteed_pct": pac_summary.pr_guaranteed_pct,
            "pr_measured_raw_pct": pac_summary.pr_measured_raw_pct,
            "raw_shortfall_pp": pac_summary.raw_shortfall_pp,
            "sensor_qc_adjustment_pp": pac_summary.sensor_qc_adjustment_pp,
            "chm_horizon_exclusion_pp": pac_summary.chm_horizon_exclusion_pp,
            "epc_retained_pile_slope_loss_pp": pac_summary.epc_retained_pile_slope_loss_pp,
            "pr_verified_epc_pct": pac_summary.pr_verified_epc_pct,
            "verified_margin_vs_guarantee_pp": pac_summary.verified_margin_vs_guarantee_pp,
            "station5_raw_pr_pct": pac_summary.station5_raw_pr_pct,
            "station5_verified_pr_pct": pac_summary.station5_verified_pr_pct,
            "station3_raw_pr_pct": pac_summary.station3_raw_pr_pct,
            "station3_pile_slope_loss_pp": pac_summary.station3_pile_slope_loss_pp,
            "raycast_r2": pac_summary.raycast_r2,
            "raycast_f1": pac_summary.raycast_f1,
            "pac_passed": pac_summary.pac_passed,
        },
        "station_pac_table": pac_summary.df_stations.to_dict(orient="records"),
        "waterfall_steps": pac_summary.waterfall_steps,
        "pile_summary": df_pile_summary.to_dict(orient="records"),
        "station5_strings": snap_0800["strings"][
            ["string_id", "tracker_id", "x_m", "y_center_m", "shaded_substrings", "v_mp_shaded_v", "string_dropout"]
        ].to_dict(orient="records"),
        "timeseries_4day": {
            "timestamp": win_4d["timestamp"].tolist(),
            "g_poa_wm2": win_4d["g_poa_wm2"].tolist(),
            "raycast_dropout_strings": win_4d["raycast_dropout_strings"].tolist(),
            "scada_dropout_strings": win_4d["scada_dropout_strings"].tolist(),
        },
        "scatter_morning": {
            "clear_ray": m_clear["raycast_dropout_strings"].tolist(),
            "clear_scada": m_clear["scada_dropout_strings"].tolist(),
            "over_ray": m_over["raycast_dropout_strings"].tolist(),
            "over_scada": m_over["scada_dropout_strings"].tolist(),
        },
        "sensitivity_curves": sens_curves,
    }

    (docs_dir / "data.js").write_text(
        "window.DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    (docs_dir / "index.html").write_text(DASHBOARD_HTML, encoding="utf-8")
    return payload
