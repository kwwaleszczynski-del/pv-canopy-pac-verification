"""Command-line entry point: run the full canopy / row-shading / PAC pipeline and write results, figures and docs.

Usage:
    python -m pv_canopy_pac                       # rerun everything from the cached inputs
    python -m pv_canopy_pac --refresh-chm         # re-download the CHM window (~11 MB of range requests)
    python -m pv_canopy_pac --output-dir out/     # write results/ and docs/ elsewhere
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .canopy_raycaster import (
    AnalysisSpec,
    analyse_forest_shading,
    clear_canopy_inside_fence,
    footprint_snapshot,
    nearest_canopy_distance_m,
    straight_edge_sensitivity,
)
from .chm_cog_reader import fetch_chm_window, wgs84_to_epsg2180
from .pac_acceptance_test import ContractSpec, dropout_agreement, low_sun_dropout_rule, run_pac_reconciliation
from .pile_slope_3d import (
    build_pile_survey,
    estimate_row_shading_loss,
    neighbour_dz,
    tracker_poa_table,
    tube_heights_at_modules,
)
from .plant_layout import LayoutSpec, ModuleSpec, build_layout, gcr
from .scada_simulator import TruthSpec, perturbed_canopy, sensor_readings, simulate_plant
from .weather import era5_to_15min, load_era5_hourly

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_TZ = "Europe/Warsaw"
log = logging.getLogger("pv_canopy_pac")


@dataclass(frozen=True)
class PipelineConfig:
    """Site, campaign and file inputs. The plant origin is a layout decision on open land west of a real forest edge."""

    chm_quadkey: str = "120213011"
    chm_rows: tuple[int, int] = (18121, 20169)
    chm_cols: tuple[int, int] = (32220, 34268)
    chm_cache: str = "inputs/chm_window_120213011.npz"
    era5_file: str = "inputs/era5_hourly_openmeteo_52.25N_19.25E.csv.gz"
    plant_origin_local_m: tuple[float, float] = (560.0, 530.0)
    campaign_start_local: str = "2025-09-08"
    campaign_end_local: str = "2025-09-22"          # exclusive
    annual_year: int = 2024
    sensitivity_heights_m: tuple[float, ...] = (10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0)
    sensitivity_setbacks_m: tuple[float, ...] = (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0)
    run_sensitivity: bool = True
    # dropout baseline without ray tracing: forest-edge blocks (canopy cover of the 100 m band east of the block above
    # this share), sun east of south and below the elevation cut, beam share of POA above the cut; plus a small grid
    baseline_edge_min_cover_pct: float = 10.0
    baseline_max_elev_deg: float = 20.0
    baseline_min_beam_share: float = 0.5
    baseline_grid_elev_deg: tuple[float, ...] = (15.0, 20.0, 25.0)
    baseline_grid_beam_share: tuple[float, ...] = (0.4, 0.5, 0.6)
    layout: LayoutSpec = field(default_factory=LayoutSpec)
    module: ModuleSpec = field(default_factory=ModuleSpec)
    analysis: AnalysisSpec = field(default_factory=AnalysisSpec)
    truth: TruthSpec = field(default_factory=TruthSpec)
    contract: ContractSpec = field(default_factory=ContractSpec)


def _local_range_utc(start_local: str, end_local: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (pd.Timestamp(start_local, tz=LOCAL_TZ).tz_convert("UTC"), pd.Timestamp(end_local, tz=LOCAL_TZ).tz_convert("UTC"))


def run_pipeline(output_root: Path | None = None, cfg: PipelineConfig = PipelineConfig(), refresh_chm: bool = False,
                 input_root: Path | None = None) -> dict:
    """Run the pipeline and write results/*.csv, results/verification.json, docs/img/*.png and the dashboard."""
    from .plots import coarse_canopy_for_dashboard, generate_all_figures, write_dashboard_assets
    from .report import update_readme

    root = output_root or REPO_ROOT
    inputs = input_root or REPO_ROOT
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Canopy window and plant layout
    chm = fetch_chm_window(cfg.chm_quadkey, *cfg.chm_rows, *cfg.chm_cols, cache_path=inputs / cfg.chm_cache, refresh=refresh_chm)
    lay = build_layout(*cfg.plant_origin_local_m, cfg.layout, cfg.module)
    blocks, strings, fence = lay["blocks"], lay["strings"], lay["fence"]
    canopy = clear_canopy_inside_fence(chm, fence)
    f = fence.iloc[0]
    lat_c, lon_c = chm.local_to_wgs84(0.5 * (f["x_min_m"] + f["x_max_m"]), 0.5 * (f["y_min_m"] + f["y_max_m"]))
    e2180, n2180 = wgs84_to_epsg2180(lat_c, lon_c)
    log.info("Plant centre %.5f N %.5f E (EPSG:2180 %.0f / %.0f)", lat_c, lon_c, e2180, n2180)

    def reach(c: np.ndarray) -> dict[str, float]:
        return {r.block_id: nearest_canopy_distance_m(c, chm.pixel_size_m, r.x_first_axis_m - 0.5 * cfg.module.length_m,
                                                      r.x_last_axis_m + 0.5 * cfg.module.length_m, r.y_south_m, r.y_north_m,
                                                      cfg.analysis.min_canopy_m) for r in blocks.itertuples()}

    reach_model = reach(canopy)
    canopy_true = perturbed_canopy(canopy, chm.pixel_size_m, cfg.truth)
    reach_true = reach(canopy_true)

    # 2. Weather, tracker angles and plane-of-array irradiance
    t0, t1 = _local_range_utc(cfg.campaign_start_local, cfg.campaign_end_local)
    era5 = load_era5_hourly(inputs / cfg.era5_file)
    weather = era5_to_15min(era5, lat_c, lon_c, t0, t1)
    poa = tracker_poa_table(weather, 0.0, cfg.truth.albedo, cfg.layout, cfg.module)
    sensors = sensor_readings(poa, weather, cfg.truth)
    valid = sensors["poa_meas_wm2"].to_numpy() >= cfg.contract.min_poa_wm2

    # 3. Pile survey, tube heights and neighbour height differences
    piles, trackers, pile_summary = build_pile_survey(lay, layout=cfg.layout, module=cfg.module)
    z_true = tube_heights_at_modules(strings, piles, trackers, use_fitted_axis=False, layout=cfg.layout)
    z_fit = tube_heights_at_modules(strings, piles, trackers, use_fitted_axis=True, layout=cfg.layout)
    dz_e, dz_w = neighbour_dz(strings, z_true)

    # 4. Analysis model (CHM raycaster) and synthetic plant (truth) runs
    log.info("Analysis raycaster over %d intervals", len(weather))
    analysis = analyse_forest_shading(canopy, chm.pixel_size_m, strings, z_fit, weather, poa, cfg.analysis, cfg.layout, reach_model)
    p_block = float(blocks["p_dc_kwp"].iloc[0])
    sim_kw = dict(pixel_size_m=chm.pixel_size_m, strings=strings, z_tube_modules=z_true, dz_east=dz_e, dz_west=dz_w,
                  weather=weather, poa=poa, p_dc_block_kwp=p_block, spec=cfg.truth, layout=cfg.layout, module=cfg.module)
    log.info("Synthetic plant: full run")
    sim_full = simulate_plant(canopy_true, row_shading=True, block_reach_m=reach_true, **sim_kw)
    log.info("Synthetic plant: rows-only and design runs")
    sim_rows = simulate_plant(None, row_shading=True, **sim_kw)
    sim_design = simulate_plant(None, row_shading=False, **sim_kw)
    row_est = estimate_row_shading_loss(strings, z_fit, weather, valid, cfg.truth.albedo, cfg.layout, cfg.module)

    # 5. PAC reconciliation and dropout validation
    pac = run_pac_reconciliation(blocks, sim_full, sim_rows, sim_design, sensors, analysis, row_est,
                                 cfg.module.gamma_p_per_c, cfg.contract)
    # share of the true row-shading loss (valid intervals) that falls before solar noon
    key = ["interval_start_utc", "block_id"]
    row_kwh = sim_design.set_index(key)["e_ac_kwh"] - sim_rows.set_index(key)["e_ac_kwh"]
    t_row = row_kwh.index.get_level_values("interval_start_utc")
    ok = pd.Series(valid, index=sensors.index).reindex(t_row).to_numpy()
    am = (weather["solar_azim_deg"] < 180.0).reindex(t_row).to_numpy()
    row_morning_share = float(row_kwh[ok & am].sum() / row_kwh[ok].sum() * 100.0)

    # canopy next to each block: the 100 m band east of the block's own east edge
    edge_rows = []
    for r in blocks.itertuples():
        y = chm.y_local_m
        x = chm.x_local_m
        x_east = r.x_last_axis_m + 0.5 * cfg.module.length_m
        iy = (y >= r.y_south_m) & (y <= r.y_north_m)
        ix = (x > x_east) & (x <= x_east + 100.0)
        band = canopy[np.ix_(iy, ix)]
        tall = band[band > cfg.analysis.min_canopy_m]
        edge_rows.append({"block_id": r.block_id, "nearest_canopy_m": reach_model[r.block_id],
                          "canopy_cover_east_100m_pct": float((band > cfg.analysis.min_canopy_m).mean() * 100.0) if band.size else 0.0,
                          "canopy_p50_east_100m_m": float(np.median(tall)) if tall.size else 0.0,
                          "canopy_p90_east_100m_m": float(np.percentile(tall, 90)) if tall.size else 0.0})
    df_edge = pd.DataFrame(edge_rows)

    df15 = analysis.merge(sim_full, on=["interval_start_utc", "block_id"])
    df15 = df15.merge(weather[["ghi_wm2", "dhi_wm2", "solar_elev_deg", "solar_azim_deg"]], left_on="interval_start_utc", right_index=True)
    df15 = df15.merge(poa[["rotation_deg", "poa_total", "poa_beam"]], left_on="interval_start_utc", right_index=True)
    df15 = df15.merge(sensors, left_on="interval_start_utc", right_index=True)
    df15["valid"] = df15["poa_meas_wm2"] >= cfg.contract.min_poa_wm2
    local = df15["interval_start_utc"].dt.tz_convert(LOCAL_TZ)
    df15.insert(1, "interval_start_local", local.dt.strftime("%Y-%m-%d %H:%M"))
    df15.insert(2, "date_local", local.dt.strftime("%Y-%m-%d"))

    day_poa = poa.assign(date=poa.index.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d")).groupby("date")[["poa_beam", "poa_total"]].sum()
    beam_share = (day_poa["poa_beam"] / day_poa["poa_total"]).rename("beam_share")
    sky = pd.cut(beam_share, [-0.01, 0.2, 0.5, 1.01], labels=["overcast", "mixed", "mostly clear"]).astype(str).rename("sky")
    days = pd.concat([beam_share, sky, (day_poa["poa_total"] * 0.25 / 1000.0).rename("poa_kwh_m2")], axis=1).reset_index()
    df15 = df15.merge(days[["date", "sky"]], left_on="date_local", right_on="date", how="left").drop(columns="date")

    vmask = df15["valid"]
    pooled = dropout_agreement(df15.loc[vmask, "model_dropout_strings"], df15.loc[vmask, "scada_dropout_strings"])
    truth_vs_scada = dropout_agreement(df15.loc[vmask, "true_dropout_strings"], df15.loc[vmask, "scada_dropout_strings"])
    val_rows = [{"scope": "all blocks", **pooled}]

    # baseline without ray tracing: low sun in the east over the blocks that border the forest
    edge_ids = sorted(df_edge.loc[df_edge["canopy_cover_east_100m_pct"] > cfg.baseline_edge_min_cover_pct, "block_id"])
    vb = df15[vmask]
    is_edge = vb["block_id"].isin(edge_ids).to_numpy()
    beam = (vb["poa_beam"] / vb["poa_total"].replace(0.0, np.nan)).fillna(0.0).to_numpy()

    def baseline(max_elev_deg: float, min_beam_share: float) -> dict:
        pred = low_sun_dropout_rule(is_edge, vb["solar_elev_deg"], vb["solar_azim_deg"], beam, max_elev_deg, min_beam_share)
        return dropout_agreement(pred.astype(float), vb["scada_dropout_strings"])

    base_scores = baseline(cfg.baseline_max_elev_deg, cfg.baseline_min_beam_share)
    grid_f1 = [baseline(e, b)["f1"] for e in cfg.baseline_grid_elev_deg for b in cfg.baseline_grid_beam_share]
    val_rows.append({"scope": "baseline: low-sun rule, all blocks", **base_scores,
                     "r2": np.nan, "mae_strings": np.nan, "bias_strings": np.nan})
    for bid, g in df15[vmask].groupby("block_id"):
        val_rows.append({"scope": bid, **dropout_agreement(g["model_dropout_strings"], g["scada_dropout_strings"])})
    for s_name, g in df15[vmask].groupby("sky"):
        val_rows.append({"scope": f"days: {s_name}", **dropout_agreement(g["model_dropout_strings"], g["scada_dropout_strings"])})
    df_val = pd.DataFrame(val_rows)

    # 6. Straight-edge setback sensitivity: PAC window and a full ERA5 year
    sens = pd.DataFrame()
    if cfg.run_sensitivity:
        y0, y1 = _local_range_utc(f"{cfg.annual_year}-01-01", f"{cfg.annual_year + 1}-01-01")
        w_year = era5_to_15min(era5, lat_c, lon_c, y0, y1)
        poa_year = tracker_poa_table(w_year, 0.0, cfg.truth.albedo, cfg.layout, cfg.module)
        hs, sbs = list(cfg.sensitivity_heights_m), list(cfg.sensitivity_setbacks_m)
        pac_v = poa["poa_total"].where(valid, 0.0)
        s_pac = straight_edge_sensitivity(weather, poa.assign(poa_total=pac_v), hs, sbs, cfg.layout)
        s_year = straight_edge_sensitivity(w_year, poa_year, hs, sbs, cfg.layout)
        sens = s_pac.rename(columns={"block_energy_loss_pct": "pac_block_loss_pct", "max_shaded_columns": "pac_max_shaded_columns"})
        sens["annual_block_loss_pct"] = s_year["block_energy_loss_pct"].to_numpy()
        sens["pac_to_annual_ratio"] = sens["pac_block_loss_pct"] / sens["annual_block_loss_pct"].replace(0.0, np.nan)

    # 7. Footprint snapshot sequence on the clearest morning
    clear_day = str(days.sort_values("beam_share", ascending=False)["date"].iloc[0])
    snap_frames = []
    day_rows = df15[(df15["date_local"] == clear_day) & df15["valid"]]
    morning = day_rows[day_rows["solar_azim_deg"] < 180.0]["interval_start_utc"].drop_duplicates()
    for t in morning:
        w = weather.loc[t]
        g = float(poa.at[t, "poa_total"])
        snap = footprint_snapshot(canopy, chm.pixel_size_m, strings, z_fit, float(w["solar_elev_deg"]), float(w["solar_azim_deg"]),
                                  float(poa.at[t, "poa_diffuse"]) / g, cfg.analysis, cfg.layout)
        snap["interval_start_local"] = t.tz_convert(LOCAL_TZ).strftime("%H:%M")
        snap["solar_elev_deg"] = float(w["solar_elev_deg"])
        snap["solar_azim_deg"] = float(w["solar_azim_deg"])
        snap_frames.append(snap)
    snaps = pd.concat(snap_frames, ignore_index=True) if snap_frames else pd.DataFrame()

    # 8. Write tables
    df_pac = pac["blocks"].merge(df_edge, on="block_id").merge(
        pile_summary[["block_id", "terrain_description", "mean_slope_ew_pct", "pile_rms_mm"]], on="block_id")
    df_pac.round(4).to_csv(results_dir / "block_pac_summary.csv", index=False)
    pile_summary.to_csv(results_dir / "pile_survey_summary.csv", index=False)
    out15 = df15.drop(columns=["interval_start_utc"]).copy()
    out15.round(4).to_csv(results_dir / "shading_15min_model_vs_scada.csv", index=False)
    df_val.round(4).to_csv(results_dir / "dropout_validation.csv", index=False)
    days.round(4).to_csv(results_dir / "campaign_days.csv", index=False)
    if not sens.empty:
        sens.round(4).to_csv(results_dir / "canopy_edge_sensitivity.csv", index=False)

    n_strings = len(strings)
    headline = {
        "site": {
            "plant_centre_lat_deg": round(lat_c, 5),
            "plant_centre_lon_deg": round(lon_c, 5),
            "plant_centre_epsg2180_m": [round(e2180, 1), round(n2180, 1)],
            "chm_source": chm.source,
            "chm_pixel_size_m": round(chm.pixel_size_m, 4),
            "chm_window_m": [round(chm.canopy_height_m.shape[1] * chm.pixel_size_m, 1),
                             round(chm.canopy_height_m.shape[0] * chm.pixel_size_m, 1)],
            "era5_cell": "52.25 N 19.25 E (Open-Meteo archive, models=era5)",
        },
        "plant": {
            "p_dc_kwp": float(blocks["p_dc_kwp"].sum()),
            "p_dc_block_kwp": p_block,
            "n_blocks": int(len(blocks)),
            "n_trackers": int(len(lay["trackers"])),
            "n_strings": n_strings,
            "n_piles": int(len(piles)),
            "gcr": round(gcr(cfg.layout, cfg.module), 4),
        },
        "campaign": {
            "start_local": cfg.campaign_start_local,
            "end_local_exclusive": cfg.campaign_end_local,
            "intervals": int(len(weather)),
            "valid_intervals": int(valid.sum()),
            "clearest_day": clear_day,
            "days_by_sky": days["sky"].value_counts().to_dict(),
        },
        "pac_plant": pac["plant"],
        "row_shading": {
            "morning_share_pct": row_morning_share,
            "fitted_ew_slope_pct": {b: float(s) for b, s in zip(row_est["block_id"], row_est["fitted_cross_slope_pct"])},
        },
        "dropout_validation_all_blocks": pooled,
        "dropout_baseline": {
            "rule": "forest-edge block, sun east of south and below max_elev_deg, beam share of POA above min_beam_share",
            "edge_blocks": edge_ids,
            "edge_min_cover_pct": cfg.baseline_edge_min_cover_pct,
            "max_elev_deg": cfg.baseline_max_elev_deg,
            "min_beam_share": cfg.baseline_min_beam_share,
            "scores": base_scores,
            "grid_elev_deg": list(cfg.baseline_grid_elev_deg),
            "grid_beam_share": list(cfg.baseline_grid_beam_share),
            "f1_grid_min": float(min(grid_f1)),
            "f1_grid_max": float(max(grid_f1)),
        },
        "true_vs_scada_dropouts": truth_vs_scada,
        "assumptions": {
            "layout": asdict(cfg.layout),
            "module": asdict(cfg.module),
            "analysis": asdict(cfg.analysis),
            "truth": asdict(cfg.truth),
            "contract": asdict(cfg.contract),
        },
    }
    verification = {"headline": headline, "waterfall": pac["waterfall"]}
    (results_dir / "verification.json").write_text(json.dumps(verification, indent=2, default=float), encoding="utf-8")

    generate_all_figures(chm, canopy, lay, df15, df_pac, pac, sens, snaps, days, pooled, root / "docs" / "img")
    write_dashboard_assets(verification, df_pac, pile_summary, df15, df_val, sens, snaps, lay, root / "docs",
                           coarse_canopy_for_dashboard(chm, canopy, f))
    if output_root is None or (root / "README.md").exists():
        update_readme(root / "README.md", results_dir)
    return verification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pv-canopy-pac",
        description="Off-site canopy shading, row shading on cross-slopes and IEC 61724-1 PAC PR reconciliation.",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT, help="Root directory for results/ and docs/ outputs.")
    parser.add_argument("--refresh-chm", action="store_true", help="Re-download the CHM window via HTTP range requests.")
    parser.add_argument("--no-sensitivity", action="store_true", help="Skip the straight-edge setback sensitivity.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(message)s")
    cfg = PipelineConfig(run_sensitivity=not args.no_sensitivity)
    out = run_pipeline(output_root=args.output_dir, cfg=cfg, refresh_chm=args.refresh_chm)
    p = out["headline"]["pac_plant"]
    v = out["headline"]["dropout_validation_all_blocks"]
    print(
        f"Plant PR raw {p['pr_raw_pct']:.2f} % -> after canopy exclusion {p['pr_verified_pct']:.2f} % "
        f"(expected {p['pr_expected_after_exclusion_pct']:.2f} %, PAC {'pass' if p['pac_pass'] else 'fail'}); "
        f"dropouts model vs SCADA R2 {v['r2']:.2f}, F1 {v['f1']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
