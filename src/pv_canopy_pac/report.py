"""Render the README result sections from results/ so that every number in them comes from the pipeline output."""

from __future__ import annotations

import json
from pathlib import Path
import re
import pandas as pd


def _f(x: float, nd: int = 2, signed: bool = False) -> str:
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "−") if s.startswith("-") else s


def _md_table(header: list[str], rows: list[list[str]], align: list[str]) -> str:
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_sections(results_dir: Path) -> dict[str, str]:
    """Markdown for every generated README section, read only from files in `results_dir`."""
    ver = json.loads((results_dir / "verification.json").read_text(encoding="utf-8"))
    h = ver["headline"]
    p = h["pac_plant"]
    v = h["dropout_validation_all_blocks"]
    tv = h["true_vs_scada_dropouts"]
    blocks = pd.read_csv(results_dir / "block_pac_summary.csv")
    piles = pd.read_csv(results_dir / "pile_survey_summary.csv")
    val = pd.read_csv(results_dir / "dropout_validation.csv")
    days = pd.read_csv(results_dir / "campaign_days.csv")
    sens_path = results_dir / "canopy_edge_sensitivity.csv"
    out: dict[str, str] = {}

    site, plant, camp = h["site"], h["plant"], h["campaign"]
    sky = camp["days_by_sky"]
    excl6 = blocks.sort_values("excluded_intervals", ascending=False).iloc[0]
    out["headline"] = "\n".join(
        [
            f"- Site: hypothetical layout at `{site['plant_centre_lat_deg']:.4f} N, {site['plant_centre_lon_deg']:.4f} E` "
            f"(EPSG:2180 `{site['plant_centre_epsg2180_m'][0]:.0f} / {site['plant_centre_epsg2180_m'][1]:.0f}`), "
            f"`{plant['p_dc_kwp'] / 1000:.2f} MWp` DC in `{plant['n_blocks']}` blocks, `{plant['n_trackers']}` trackers, "
            f"`{plant['n_strings']}` strings, `{plant['n_piles']:,}` piles, GCR `{plant['gcr']:.3f}`.",
            f"- Canopy: Meta/WRI CHM tile `{site['chm_source']['quadkey']}`, a "
            f"`{site['chm_window_m'][0]:.0f} m x {site['chm_window_m'][1]:.0f} m` window at `{site['chm_pixel_size_m']:.2f} m` "
            f"ground pixels, read with `{site['chm_source']['bytes_downloaded'] / 1e6:.1f} MB` of range requests from a "
            f"`{site['chm_source']['tile_bytes'] / 1e6:.0f} MB` tile.",
            f"- Campaign: `{camp['start_local']}` to `{camp['end_local_exclusive']}` (exclusive), ERA5 weather, "
            f"`{camp['valid_intervals']}` valid 15-minute intervals (G_POA >= `{h['assumptions']['contract']['min_poa_wm2']:.0f} W/m2`); "
            f"days by tracker-plane beam share: `{sky.get('mostly clear', 0)}` mostly clear, `{sky.get('mixed', 0)}` mixed, "
            f"`{sky.get('overcast', 0)}` overcast.",
            f"- Plant PR (temperature-corrected): raw **`{_f(p['pr_raw_pct'])} %`** vs expected `{_f(p['pr_expected_pct'])} %` "
            f"(`{_f(p['raw_vs_expected_pp'], signed=True)} pp`); after excluding canopy-shaded intervals **`{_f(p['pr_verified_pct'])} %`** "
            f"vs expected `{_f(p['pr_expected_after_exclusion_pct'])} %` (`{_f(p['verified_vs_expected_pp'], signed=True)} pp`). "
            f"PAC threshold at `{p['tolerance_rel'] * 100:.0f} %` tolerance: `{_f(p['pac_threshold_pct'])} %` -> "
            f"raw **{'pass' if p['pac_pass_raw'] else 'fail'}**, after exclusion **{'pass' if p['pac_pass'] else 'fail'}**.",
            f"- Plant losses vs the design model (true values injected by the synthetic plant; analysis estimates in brackets; "
            f"both sides use the same shading geometry, see Method 5): "
            f"off-site canopy `{_f(p['forest_loss_true_pp'])} pp` (`{_f(p['forest_loss_model_pp'])}`), row-to-row shading under "
            f"flat-terrain backtracking `{_f(p['row_loss_true_pp'])} pp` (`{_f(p['row_loss_model_pp'])}`).",
            f"- Canopy exclusion removes `{_f(p['excluded_share_pct'], 1)} %` of the plant's valid block-intervals; on "
            f"`{excl6['block_id']}` it removes `{int(excl6['excluded_intervals'])}` of `{int(excl6['valid_intervals'])}` intervals "
            f"(nearest canopy `{excl6['nearest_canopy_m']:.0f} m` from its trackers).",
            f"- Dropout check (analysis raycaster vs synthetic SCADA from the same raycaster on a perturbed canopy, not an "
            f"independent check; all blocks, `{v['n_intervals']}` block-intervals): "
            f"R² **`{_f(v['r2'])}`**, interval F1 **`{_f(v['f1'])}`** (precision `{_f(v['precision'])}`, recall `{_f(v['recall'])}`), "
            f"MAE `{_f(v['mae_strings'])}` strings. The simulator's own dropouts vs its noisy SCADA: R² `{_f(tv['r2'], 3)}`.",
        ]
    )

    rows = []
    for _, r in blocks.iterrows():
        rows.append(
            [
                f"**{r['block_id']}**",
                f"{r['nearest_canopy_m']:.0f}",
                f"{r['fitted_cross_slope_pct']:.2f}",
                _f(r["pr_expected_pct"]),
                _f(r["pr_raw_pct"]),
                _f(r["raw_vs_expected_pp"], signed=True),
                f"{int(r['excluded_intervals'])} / {int(r['valid_intervals'])}",
                _f(r["pr_verified_pct"]),
                _f(r["verified_vs_expected_pp"], signed=True),
                "pass" if r["pac_pass"] else "**fail**",
                f"{_f(r['forest_loss_true_pp'])} ({_f(r['forest_loss_model_pp'])})",
                f"{_f(r['row_loss_true_pp'])} ({_f(r['row_loss_model_pp'])})",
                _f(r["slope_aware_gain_model_pp"]),
            ]
        )
    rows.append(
        [
            "**Plant**",
            "",
            "",
            _f(p["pr_expected_pct"]),
            _f(p["pr_raw_pct"]),
            _f(p["raw_vs_expected_pp"], signed=True),
            f"{_f(p['excluded_share_pct'], 1)} %",
            _f(p["pr_verified_pct"]),
            _f(p["verified_vs_expected_pp"], signed=True),
            "pass" if p["pac_pass"] else "**fail**",
            f"{_f(p['forest_loss_true_pp'])} ({_f(p['forest_loss_model_pp'])})",
            f"{_f(p['row_loss_true_pp'])} ({_f(p['row_loss_model_pp'])})",
            "",
        ]
    )
    out["block_table"] = _md_table(
        ["Block", "Nearest canopy [m]", "Fitted E-W slope [%]", "Expected PR [%]", "Raw PR [%]", "Raw vs exp. [pp]",
         "Excluded intervals", "PR after excl. [%]", "vs exp. after excl. [pp]", "PAC", "Canopy loss true (model) [pp]",
         "Row-shading loss true (model) [pp]", "Slope-aware gain, model [pp]"],
        rows,
        ["l", "r", "r", "r", "r", "r", "r", "r", "r", "l", "r", "r", "r"],
    )

    vrows = []
    for _, r in val.iterrows():
        nan = lambda x, nd=2: "n/a" if pd.isna(x) else _f(x, nd)
        vrows.append([r["scope"], str(int(r["n_intervals"])), nan(r["r2"]), nan(r["f1"]), nan(r["precision"]), nan(r["recall"]),
                      _f(r["mae_strings"]), _f(r["bias_strings"], signed=True), f"{int(r['tp'])} / {int(r['fp'])} / {int(r['fn'])}"])
    out["validation_table"] = _md_table(
        ["Scope", "Intervals", "R²", "F1", "Precision", "Recall", "MAE [strings]", "Bias [strings]", "TP / FP / FN"],
        vrows,
        ["l", "r", "r", "r", "r", "r", "r", "r", "r"],
    )

    prow = [[f"**{r['block_id']}**", r["terrain_description"], str(int(r["n_trackers"])), str(int(r["n_piles_total"])),
             _f(r["mean_slope_ns_pct"]), _f(r["mean_slope_ew_pct"]), _f(r["max_abs_slope_ew_pct"]),
             f"{r['pile_rms_mm']:.1f}", f"{r['max_pile_dev_mm']:.1f}", f"{r['min_clearance_m']:.3f}"] for _, r in piles.iterrows()]
    out["pile_table"] = _md_table(
        ["Block", "Terrain (synthetic)", "Trackers", "Piles", "Mean N-S slope [%]", "Mean E-W slope [%]", "Max abs E-W slope [%]",
         "Pile RMS [mm]", "Max pile dev. [mm]", "Min clearance [m]"],
        prow,
        ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"],
    )

    drow = [[r["date"], f"{r['beam_share']:.2f}", r["sky"], f"{r['poa_kwh_m2']:.2f}"] for _, r in days.iterrows()]
    out["days_table"] = _md_table(["Date", "Beam share of POA", "Class", "POA [kWh/m2]"], drow, ["l", "r", "l", "r"])

    a = h["assumptions"]
    m, lay_a, t_a, c_a, an = a["module"], a["layout"], a["truth"], a["contract"], a["analysis"]
    arows = [
        ["Module", f"{m['p_stc_w']:.0f} Wp, Voc {m['v_oc_v']} V, Vmp {m['v_mp_v']} V, Isc {m['i_sc_a']} A, gamma_P {m['gamma_p_per_c'] * 100:.2f} %/K, "
                   f"{m['length_m']} m x {m['width_m']} m, {m['half_cells_along_length']} half-cells along the length"],
        ["Tracker / block", f"1P, {lay_a['strings_per_tracker']} strings x {lay_a['modules_per_string']} modules per tracker on one MPPT, "
                            f"{lay_a['tracker_columns_per_block']} columns x {lay_a['trackers_per_column']} trackers per block, pitch {lay_a['row_pitch_m']} m, "
                            f"hub {lay_a['hub_height_m']} m, +/-{lay_a['max_rotation_deg']:.0f} deg, flat-terrain backtracking without margin"],
        ["Loss chain (synthetic plant and design model)", f"soiling {t_a['soiling_loss'] * 100:.1f} %, LID/quality {t_a['module_quality_lid_loss'] * 100:.1f} %, "
                            f"DC wiring {t_a['dc_wiring_loss'] * 100:.1f} %, mismatch {t_a['module_mismatch_loss'] * 100:.1f} %, inverter {t_a['inverter_efficiency'] * 100:.1f} %, "
                            f"AC {t_a['ac_loss'] * 100:.1f} %, albedo {t_a['albedo']:.2f}, ASHRAE IAM, Faiman temperature, no clipping"],
        ["Synthetic plant only", f"CHM height error sigma {t_a['canopy_error_sigma_m']} m (correlation {t_a['canopy_error_corr_m']} m), crown transmittance "
                            f"{t_a['crown_transmittance']:.2f}, string current noise {t_a['string_current_noise_rel'] * 100:.0f} %, POA sensor noise "
                            f"{t_a['poa_sensor_noise_rel'] * 100:.1f} %, module temperature noise {t_a['tmod_sensor_noise_c']} K"],
        ["Analysis model", f"{an['samples_per_string']} axis samples per string, canopy above {an['min_canopy_m']:.0f} m opaque, rays up to {an['max_ray_m']:.0f} m"],
        ["SCADA dropout rule", f"string current < {t_a['dropout_current_ratio']:.1f} x 90th-percentile string current of the block"],
        ["Contract (hypothetical)", f"G_POA >= {c_a['min_poa_wm2']:.0f} W/m2, T_ref {c_a['t_ref_c']:.0f} degC, tolerance {c_a['tolerance_rel'] * 100:.0f} % on expected PR"],
    ]
    out["assumptions_table"] = _md_table(["Input", "Value"], arows, ["l", "l"])

    if sens_path.exists():
        s = pd.read_csv(sens_path)
        sb = sorted(s["setback_m"].unique())
        srows = []
        for h_m in sorted(s["tree_height_m"].unique()):
            sub = s[s["tree_height_m"] == h_m].set_index("setback_m")
            srows.append([f"**{h_m:.0f} m**"] + [f"{sub.at[x, 'pac_block_loss_pct']:.2f} ({sub.at[x, 'annual_block_loss_pct']:.2f})" for x in sb])
        out["sensitivity_table"] = _md_table(["Tree height"] + [f"{x:.0f} m" for x in sb], srows, ["l"] + ["r"] * len(sb))
    return out


def update_readme(readme_path: Path, results_dir: Path) -> None:
    """Replace every `<!-- BEGIN name -->...<!-- END name -->` block in the README with freshly rendered markdown."""
    text = readme_path.read_text(encoding="utf-8")
    for name, md in render_sections(results_dir).items():
        pattern = re.compile(rf"(<!-- BEGIN {name} -->\n)(?:.*?\n)?(<!-- END {name} -->)", re.S)
        text = pattern.sub(lambda m: m.group(1) + md + "\n" + m.group(2), text)
    readme_path.write_text(text, encoding="utf-8")


def readme_sections(readme_path: Path) -> dict[str, str]:
    """Generated sections currently in the README (used by the consistency test)."""
    text = readme_path.read_text(encoding="utf-8")
    return {m.group(1): m.group(2) for m in re.finditer(r"<!-- BEGIN (\w+) -->\n(.*?)\n<!-- END \1 -->", text, re.S)}
