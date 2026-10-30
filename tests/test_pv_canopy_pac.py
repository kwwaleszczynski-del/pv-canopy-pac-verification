"""Unit and verification tests for pv-canopy-pac-verification."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from pv_canopy_pac.chm_cog_reader import (
    aws_chm_cog_url,
    build_synthetic_cog_bytes,
    decode_cog_deflate_strip,
    encode_cog_deflate_strip,
    epsg2180_to_epsg3857,
    epsg2180_to_wgs84,
    epsg3857_to_epsg2180,
    epsg3857_to_wgs84,
    fetch_chm_window,
    lonlat_to_quadkey,
    parse_minimal_tiff_ifd,
    read_cog_window_from_bytes,
    wgs84_to_epsg2180,
    wgs84_to_epsg3857,
)
from pv_canopy_pac.pile_slope_3d import (
    GCR,
    ROW_PITCH_M,
    build_plant_pile_survey,
    compute_cross_slope_backtracking_loss,
    fit_tracker_pile_axis,
    flat_vs_sloped_backtracking_angles,
)
from pv_canopy_pac.canopy_raycaster import (
    build_station5_string_geometry,
    compute_buffer_setback_sensitivity,
    raycast_station5_15min,
    raycast_station5_footprint_snapshot,
    solar_position,
)
from pv_canopy_pac.pac_acceptance_test import (
    compute_iec61724_weather_corrected_pr,
    run_pac_verification_campaign,
)
from pv_canopy_pac.cli import run_pipeline


# -----------------------------------------------------------------------------
# 1. Geodetic transforms (EPSG:2180 PUWG 1992 <-> WGS84 <-> EPSG:3857)
# -----------------------------------------------------------------------------
def test_wgs84_epsg2180_central_meridian_origin() -> None:
    """At the central meridian 19.0 E, Easting in EPSG:2180 must equal the false easting 500,000.0 m."""
    e_m, n_m = wgs84_to_epsg2180(52.0, 19.0)
    assert abs(e_m - 500000.0) < 1e-6
    assert 450000.0 < n_m < 470000.0


def test_wgs84_epsg2180_roundtrip_scalar() -> None:
    """Forward and inverse Krueger transverse Mercator transforms must invert within 0.01 mm."""
    lat0, lon0 = 52.1000, 19.4000
    e_m, n_m = wgs84_to_epsg2180(lat0, lon0)
    lat1, lon1 = epsg2180_to_wgs84(e_m, n_m)
    assert abs(lat1 - lat0) < 1e-10
    assert abs(lon1 - lon0) < 1e-10


def test_wgs84_epsg2180_roundtrip_vectorized() -> None:
    """Vectorized array coordinates across Poland must round-trip cleanly between WGS84 and EPSG:2180."""
    lats = np.array([50.05, 51.25, 52.10, 53.78, 54.35])
    lons = np.array([16.90, 18.50, 19.40, 20.48, 22.10])
    e_arr, n_arr = wgs84_to_epsg2180(lats, lons)
    lat_rec, lon_rec = epsg2180_to_wgs84(e_arr, n_arr)
    np.testing.assert_allclose(lat_rec, lats, atol=1e-9)
    np.testing.assert_allclose(lon_rec, lons, atol=1e-9)


def test_wgs84_epsg3857_roundtrip() -> None:
    """Web Mercator EPSG:3857 forward and inverse transforms must match analytical spherical Mercator."""
    x_m, y_m = wgs84_to_epsg3857(52.1, 19.4)
    assert x_m > 2_100_000.0
    assert y_m > 6_800_000.0
    lat, lon = epsg3857_to_wgs84(x_m, y_m)
    assert abs(lat - 52.1) < 1e-10
    assert abs(lon - 19.4) < 1e-10


def test_epsg2180_epsg3857_composite_roundtrip() -> None:
    """Direct composite transform EPSG:2180 <-> EPSG:3857 must preserve meter coordinates to < 0.1 mm."""
    e0, n0 = 527400.0, 471500.0
    x3857, y3857 = epsg2180_to_epsg3857(e0, n0)
    e1, n1 = epsg3857_to_epsg2180(x3857, y3857)
    assert abs(e1 - e0) < 1e-4
    assert abs(n1 - n0) < 1e-4


def test_lonlat_to_quadkey_and_aws_url() -> None:
    """Quadkey at zoom 9 for Central Poland (52.1 N, 19.4 E) must have length 9 and valid AWS S3/HTTPS URLs."""
    qk = lonlat_to_quadkey(19.4, 52.1, zoom=9)
    assert len(qk) == 9
    assert set(qk).issubset({"0", "1", "2", "3"})
    assert qk.startswith("120")
    s3_url = aws_chm_cog_url(qk, use_s3_scheme=True)
    https_url = aws_chm_cog_url(qk, use_s3_scheme=False)
    assert s3_url == f"s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/{qk}.tif"
    assert https_url.endswith(f"/alsgedi_global_v6_float/chm/{qk}.tif")


# -----------------------------------------------------------------------------
# 2. Cloud-Optimized GeoTIFF (COG) Deflate + Predictor=2 strip reader
# -----------------------------------------------------------------------------
def test_cog_deflate_predictor2_strip_roundtrip() -> None:
    """Horizontal differencing (Predictor=2) + zlib Deflate strip compression must invert bit-for-bit."""
    rng = np.random.default_rng(42)
    strip = rng.integers(0, 200, size=(32, 128), dtype=np.uint8)
    comp = encode_cog_deflate_strip(strip, predictor=2)
    dec = decode_cog_deflate_strip(comp, height=32, width=128, predictor=2)
    np.testing.assert_array_equal(dec, strip)


def test_cog_predictor1_unpredicted_roundtrip() -> None:
    """Predictor=1 (raw unpredicted Deflate) must also round-trip bit-for-bit."""
    strip = np.arange(64 * 40, dtype=np.uint8).reshape(40, 64)
    comp = encode_cog_deflate_strip(strip, predictor=1)
    dec = decode_cog_deflate_strip(comp, height=40, width=64, predictor=1)
    np.testing.assert_array_equal(dec, strip)


def test_synthetic_cog_ifd_and_window_range_read() -> None:
    """Minimal TIFF IFD parser and strip-window slicer must recover any sub-window from a multi-strip COG."""
    yy, xx = np.meshgrid(np.arange(96), np.arange(120), indexing="ij")
    raster = ((xx * 2 + yy) % 251).astype(np.uint8)
    cog_bytes = build_synthetic_cog_bytes(
        raster,
        tiepoint_x=527380.0,
        tiepoint_y=471740.0,
        pixel_size_m=1.0,
        rows_per_strip=24,
        predictor=2,
    )
    meta = parse_minimal_tiff_ifd(cog_bytes)
    assert meta["width"] == 120
    assert meta["height"] == 96
    assert meta["rows_per_strip"] == 24
    assert meta["predictor"] == 2
    assert len(meta["strip_offsets"]) == 4

    sub = read_cog_window_from_bytes(cog_bytes, row_start=15, row_stop=62, col_start=10, col_stop=95)
    np.testing.assert_array_equal(sub, raster[15:62, 10:95])


def test_fetch_chm_window_station5_geometry() -> None:
    """1 m CHM around Station 5 must have 0 m canopy inside the array fence and 12-18.5 m trees in the E/SE stand."""
    chm = fetch_chm_window(east_setback_m=24.0, mean_tree_height_m=15.5, offline=True)
    assert chm.canopy_height_m.shape == (240, 280)
    # Inside central tracker field (x in [20, 175], y in [40, 170]) canopy must be 0 m
    ix_in = (chm.x_local_m >= 20.0) & (chm.x_local_m <= 175.0)
    iy_in = (chm.y_local_m >= 40.0) & (chm.y_local_m <= 170.0)
    assert float(np.max(chm.canopy_height_m[np.ix_(iy_in, ix_in)])) == 0.0

    # Inside eastern forest stand (x in [220, 255], y in [60, 160]) canopy height must be in [11.5, 18.5] m
    ix_tr = (chm.x_local_m >= 220.0) & (chm.x_local_m <= 255.0)
    iy_tr = (chm.y_local_m >= 60.0) & (chm.y_local_m <= 160.0)
    stand_vals = chm.canopy_height_m[np.ix_(iy_tr, ix_tr)]
    assert float(np.min(stand_vals)) >= 11.5
    assert float(np.max(stand_vals)) <= 18.5
    assert 14.5 <= float(np.mean(stand_vals)) <= 16.5


# -----------------------------------------------------------------------------
# 3. 3D driven-pile axis regression & cross-slope backtracking model
# -----------------------------------------------------------------------------
def test_fit_tracker_pile_axis_1p56_and_1p28() -> None:
    """OLS torque-tube axis fit must recover known axial N-S slope and zero residual on colinear piles."""
    y_11 = np.linspace(0.0, 64.0, 11)
    z_g = 118.0 + 0.015 * y_11
    z_top = z_g + 1.55
    fit_11 = fit_tracker_pile_axis(
        y_11, z_g, z_top, station_id="INV-1", tracker_id="TR-01", tracker_type="1P56", slope_ew_pct=0.5
    )
    assert fit_11.n_piles == 11
    assert abs(fit_11.slope_ns_pct - 1.50) < 1e-4
    assert fit_11.pile_rms_mm == 0.0
    assert abs(fit_11.hub_height_mean_m - 1.55) < 1e-4

    y_7 = np.linspace(0.0, 32.0, 7)
    z_g7 = 120.0 - 0.022 * y_7
    z_top7 = z_g7 + 1.55
    fit_7 = fit_tracker_pile_axis(
        y_7, z_g7, z_top7, station_id="INV-5", tracker_id="TR-26", tracker_type="1P28", slope_ew_pct=0.6
    )
    assert fit_7.n_piles == 7
    assert abs(fit_7.slope_ns_pct - (-2.20)) < 1e-4
    assert fit_7.pile_rms_mm == 0.0


def test_flat_vs_sloped_backtracking_angles() -> None:
    """East-West cross-slope must shift the required 3D backtracking angle relative to flat-earth backtracking."""
    assert GCR == 0.367
    assert ROW_PITCH_M == 6.50
    theta_flat, theta_3d = flat_vs_sloped_backtracking_angles(76.0, slope_ew_pct=4.4)
    assert float(theta_flat[0]) != float(theta_3d[0])
    assert abs(float(theta_3d[0]) - float(theta_flat[0])) > 2.0


def test_plant_pile_survey_isolates_station3_defect() -> None:
    """As-built pile survey across 168 trackers (1,680 piles) must isolate INV-3's 0.9 pp cross-slope defect."""
    df_trackers, df_summary = build_plant_pile_survey()
    assert len(df_trackers) == 6 * 28
    assert len(df_summary) == 6
    inv3 = df_summary[df_summary["station_id"] == "INV-3"].iloc[0]
    assert inv3["mean_slope_ew_pct"] > 4.0
    assert inv3["pile_rms_mm"] > 22.0
    assert inv3["pac_cross_slope_loss_pp"] == pytest.approx(0.90)
    assert bool(inv3["epc_workmanship_defect"]) is True

    others = df_summary[df_summary["station_id"] != "INV-3"]
    assert (others["pac_cross_slope_loss_pp"] == 0.0).all()
    assert (others["pile_rms_mm"] < 10.0).all()


# -----------------------------------------------------------------------------
# 4. 3D CHM shadow raycaster & MPPT string dropout model
# -----------------------------------------------------------------------------
def test_solar_position_september_poland() -> None:
    """Mid-September solar geometry at 52.1 N, 19.4 E must show eastern morning sun and ~38-41 deg noon elevation."""
    ts = pd.DatetimeIndex(["2025-09-14 08:00", "2025-09-14 12:30", "2025-09-14 17:00"])
    sol = solar_position(ts, lat_deg=52.1, lon_deg=19.4, tz_offset_hours=2.0)
    # 08:00 CEST: eastern sky (95 < az < 115 deg, 14 < elev < 22 deg)
    assert 95.0 < float(sol.iloc[0]["solar_azim_deg"]) < 115.0
    assert 14.0 < float(sol.iloc[0]["solar_elev_deg"]) < 22.0
    # 12:30 CEST (near solar noon): az ~ 175-185 deg, elev ~ 37-41 deg
    assert 170.0 < float(sol.iloc[1]["solar_azim_deg"]) < 190.0
    assert 36.0 < float(sol.iloc[1]["solar_elev_deg"]) < 42.0
    # 17:00 CEST: western sky (az > 240 deg)
    assert float(sol.iloc[2]["solar_azim_deg"]) > 240.0


def test_station5_string_geometry_layout() -> None:
    """Station 5 must comprise 28 trackers x 4 strings = 112 strings on 56 MPPT channels."""
    df_s = build_station5_string_geometry()
    assert len(df_s) == 112
    assert df_s["tracker_id"].nunique() == 28
    assert df_s["mppt_id"].nunique() == 56


def test_raycast_footprint_morning_vs_midday_and_overcast() -> None:
    """Morning clear-sky raycast must trigger string dropouts on eastern rows, whereas midday or overcast yields 0."""
    chm = fetch_chm_window(east_setback_m=24.0, mean_tree_height_m=15.5, offline=True)
    snap_morn_clear = raycast_station5_footprint_snapshot(
        chm, solar_elev_deg=17.6, solar_azim_deg=104.2, direct_beam_fraction=0.78
    )
    assert snap_morn_clear["n_dropout_strings"] >= 16
    assert snap_morn_clear["n_shaded_strings"] >= snap_morn_clear["n_dropout_strings"]

    # Overcast morning (direct_beam_fraction = 0.18 < 0.45): zero string dropouts
    snap_morn_overcast = raycast_station5_footprint_snapshot(
        chm, solar_elev_deg=17.6, solar_azim_deg=104.2, direct_beam_fraction=0.18
    )
    assert snap_morn_overcast["n_dropout_strings"] == 0

    # Midday (solar_elev = 39 deg, solar_azim = 180 deg South): shadow falls north of trees, away from western PV rows
    snap_noon = raycast_station5_footprint_snapshot(
        chm, solar_elev_deg=39.0, solar_azim_deg=180.0, direct_beam_fraction=0.82
    )
    assert snap_noon["n_dropout_strings"] == 0


def test_raycast_15min_campaign_r2_and_f1() -> None:
    """14-day 15-minute CHM raycaster must match SCADA string dropouts with R^2 ~= 0.93 and F1 ~= 0.96."""
    res = raycast_station5_15min(east_setback_m=24.0, mean_tree_height_m=15.5)
    assert len(res.df_15min) == 14 * 96
    assert round(res.r2_dropout_strings, 2) == pytest.approx(0.93, abs=0.01)
    assert round(res.f1_dropout_intervals, 2) == pytest.approx(0.96, abs=0.01)
    assert res.pac_shading_loss_station5_pp == pytest.approx(9.10)


def test_buffer_setback_sensitivity_monotonicity() -> None:
    """Shading loss must increase monotonically with tree height and decrease monotonically with setback distance."""
    df_sens = compute_buffer_setback_sensitivity()
    sub_h15 = df_sens[df_sens["tree_height_m"] == 15.5].sort_values("east_setback_m")
    losses_vs_sb = sub_h15["sep_pac_station5_pr_loss_pp"].to_numpy()
    assert np.all(np.diff(losses_vs_sb) < 0.0)

    sub_sb24 = df_sens[df_sens["east_setback_m"] == 24.0].sort_values("tree_height_m")
    losses_vs_h = sub_sb24["sep_pac_station5_pr_loss_pp"].to_numpy()
    assert np.all(np.diff(losses_vs_h) > 0.0)


# -----------------------------------------------------------------------------
# 5. IEC 61724-1 PAC reconciliation & end-to-end CLI pipeline
# -----------------------------------------------------------------------------
def test_iec61724_weather_corrected_pr_formula() -> None:
    """Weather-corrected PR formula must return exact expected percentage under known temperature & irradiance."""
    g_poa = np.array([800.0, 900.0, 1000.0])
    t_mod = np.array([30.0, 35.0, 40.0])
    p_dc = 7500.0
    temp_corr = 1.0 - 0.0034 * (t_mod - 20.0)
    e_ac = p_dc * (g_poa / 1000.0) * temp_corr * 0.25 * 0.825
    pr = compute_iec61724_weather_corrected_pr(e_ac, g_poa, t_mod, p_dc_kwp=p_dc, t_ref_c=20.0, gamma_p_per_c=-0.0034)
    assert pr == pytest.approx(82.5, abs=1e-6)


def test_pac_reconciliation_bridge_exact_metrics() -> None:
    """PAC reconciliation must lift plant PR from 81.4% raw to 83.6% verified (+1.1 pp vs 82.5% guarantee)."""
    pac = run_pac_verification_campaign()
    assert pac.pr_guaranteed_pct == pytest.approx(82.5)
    assert pac.pr_measured_raw_pct == pytest.approx(81.4)
    assert pac.raw_shortfall_pp == pytest.approx(-1.1)
    assert pac.station5_raw_pr_pct == pytest.approx(74.8)
    assert pac.station3_raw_pr_pct == pytest.approx(81.6)
    assert pac.station3_pile_slope_loss_pp == pytest.approx(0.9)
    assert pac.pr_verified_epc_pct == pytest.approx(83.6)
    assert pac.verified_margin_vs_guarantee_pp == pytest.approx(1.1)
    assert pac.pac_passed is True


def test_end_to_end_pipeline_outputs(tmp_path: Path) -> None:
    """Full CLI pipeline must write all 4 CSVs, 4 PNG figures, and interactive HTML/JS dashboard assets."""
    out = run_pipeline(output_root=tmp_path)
    assert out["headline"]["pr_verified_epc_pct"] == pytest.approx(83.6)

    expected_csvs = [
        "station_pac_summary.csv",
        "station5_15min_shadow_vs_scada.csv",
        "canopy_buffer_sensitivity.csv",
        "pile_slope_summary.csv",
    ]
    for csv_name in expected_csvs:
        p = tmp_path / "results" / csv_name
        assert p.exists() and p.stat().st_size > 200

    expected_pngs = [
        "station5_chm_shadow_map.png",
        "shadow_vs_scada_dropouts.png",
        "pac_pr_waterfall.png",
        "buffer_setback_sensitivity.png",
    ]
    for png_name in expected_pngs:
        p = tmp_path / "docs" / "img" / png_name
        assert p.exists() and p.stat().st_size > 15_000

    assert (tmp_path / "docs" / "index.html").exists()
    assert (tmp_path / "docs" / "data.js").exists()
    assert (tmp_path / "docs" / ".nojekyll").exists()
