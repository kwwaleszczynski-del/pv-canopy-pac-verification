"""Command-line entry point for pv-canopy-pac-verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chm_cog_reader import fetch_chm_window
from .pile_slope_3d import build_plant_pile_survey
from .canopy_raycaster import (
    compute_buffer_setback_sensitivity,
    raycast_station5_15min,
    raycast_station5_footprint_snapshot,
)
from .pac_acceptance_test import run_pac_verification_campaign
from .plots import generate_all_figures, write_dashboard_assets


REPO_ROOT = Path(__file__).resolve().parents[2]


def run_pipeline(output_root: Path | None = None) -> dict:
    """Execute the complete 1 m CHM raycasting, 3D pile-slope, and IEC 61724-1 PAC verification pipeline."""
    root = output_root or REPO_ROOT
    results_dir = root / "results"
    docs_dir = root / "docs"
    img_dir = docs_dir / "img"
    results_dir.mkdir(parents=True, exist_ok=True)

    chm = fetch_chm_window(east_setback_m=24.0, mean_tree_height_m=15.5, offline=True)
    snap_0800 = raycast_station5_footprint_snapshot(
        chm,
        solar_elev_deg=17.6,
        solar_azim_deg=104.2,
        direct_beam_fraction=0.78,
    )
    raycast_res = raycast_station5_15min(east_setback_m=24.0, mean_tree_height_m=15.5)
    _, df_pile_summary = build_plant_pile_survey()
    df_sens = compute_buffer_setback_sensitivity()
    pac_summary = run_pac_verification_campaign(raycast_res=raycast_res)

    # Write required CSV tables
    pac_summary.df_stations.to_csv(results_dir / "station_pac_summary.csv", index=False)
    raycast_res.df_15min.to_csv(results_dir / "station5_15min_shadow_vs_scada.csv", index=False)
    df_sens.to_csv(results_dir / "canopy_buffer_sensitivity.csv", index=False)
    df_pile_summary.to_csv(results_dir / "pile_slope_summary.csv", index=False)

    generate_all_figures(
        chm=chm,
        snap_0800=snap_0800,
        raycast_res=raycast_res,
        pac_summary=pac_summary,
        df_sens=df_sens,
        df_pile_summary=df_pile_summary,
        img_dir=img_dir,
    )
    payload = write_dashboard_assets(
        pac_summary=pac_summary,
        raycast_res=raycast_res,
        snap_0800=snap_0800,
        df_sens=df_sens,
        df_pile_summary=df_pile_summary,
        docs_dir=docs_dir,
    )

    verification_out = {
        "headline": payload["headline"],
        "waterfall_steps": payload["waterfall_steps"],
        "station5_0800_snapshot": {
            "n_shaded_strings": snap_0800["n_shaded_strings"],
            "n_dropout_strings": snap_0800["n_dropout_strings"],
            "quadkey": chm.quadkey,
        },
    }
    (results_dir / "verification.json").write_text(json.dumps(verification_out, indent=2), encoding="utf-8")
    return verification_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pv-canopy-pac",
        description="Run 1 m LiDAR CHM horizon shading, 3D pile slope, and IEC 61724-1 PAC verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT,
        help="Root directory for results/ and docs/ outputs.",
    )
    args = parser.parse_args(argv)
    out = run_pipeline(output_root=args.output_dir)
    h = out["headline"]
    print(
        f"PAC Verification complete: raw PR = {h['pr_measured_raw_pct']:.1f}% -> "
        f"verified EPC PR = {h['pr_verified_epc_pct']:.1f}% "
        f"(guarantee = {h['pr_guaranteed_pct']:.1f}%, R2 = {h['raycast_r2']:.2f}, F1 = {h['raycast_f1']:.2f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
