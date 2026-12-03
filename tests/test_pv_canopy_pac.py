"""Property and invariant tests for pv-canopy-pac-verification (no test checks a headline result value)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pv_canopy_pac.canopy_raycaster import (
    bypass_step_pair,
    clear_canopy_inside_fence,
    coarse_canopy_max,
    raycast_canopy_hits,
    straight_edge_sensitivity,
)
from pv_canopy_pac.chm_cog_reader import (
    aws_chm_cog_url,
    build_synthetic_cog_bytes,
    decode_cog_deflate_strip,
    encode_cog_deflate_strip,
    epsg2180_to_epsg3857,
    epsg2180_to_wgs84,
    epsg3857_to_epsg2180,
    epsg3857_to_wgs84,
    load_chm_window,
    lonlat_to_quadkey,
    parse_minimal_tiff_ifd,
    read_cog_window_from_bytes,
    read_remote_strip_window,
    wgs84_to_epsg2180,
    wgs84_to_epsg3857,
)
from pv_canopy_pac.cli import REPO_ROOT, PipelineConfig, run_pipeline
from pv_canopy_pac.pac_acceptance_test import compute_iec61724_weather_corrected_pr, dropout_agreement, low_sun_dropout_rule
from pv_canopy_pac.pile_slope_3d import (
    backtracking_rotation_deg,
    build_pile_survey,
    fit_tracker_pile_axis,
    half_cut_module_factor,
    row_shaded_fraction,
)
from pv_canopy_pac.plant_layout import DEFAULT_TERRAIN, LayoutSpec, ModuleSpec, build_layout, gcr
from pv_canopy_pac.report import readme_sections, render_sections
from pv_canopy_pac.scada_simulator import solve_mppt_pairs
from pv_canopy_pac.weather import haurwitz_clearsky_ghi, solar_position

CHM_CACHE = REPO_ROOT / "inputs" / "chm_window_120213011.npz"
GCR = gcr(LayoutSpec(), ModuleSpec())


# -----------------------------------------------------------------------------
# 1. Geodetic transforms and tile addressing
# -----------------------------------------------------------------------------
def test_wgs84_epsg2180_central_meridian_origin() -> None:
    e_m, n_m = wgs84_to_epsg2180(52.0, 19.0)
    assert abs(e_m - 500000.0) < 1e-6
    assert 450000.0 < n_m < 470000.0


def test_wgs84_epsg2180_roundtrip_vectorized() -> None:
    lats = np.array([50.05, 51.25, 52.10, 53.78, 54.35])
    lons = np.array([16.90, 18.50, 19.40, 20.48, 22.10])
    e_arr, n_arr = wgs84_to_epsg2180(lats, lons)
    lat_rec, lon_rec = epsg2180_to_wgs84(e_arr, n_arr)
    np.testing.assert_allclose(lat_rec, lats, atol=1e-9)
    np.testing.assert_allclose(lon_rec, lons, atol=1e-9)


def test_web_mercator_roundtrips() -> None:
    x_m, y_m = wgs84_to_epsg3857(52.1, 19.4)
    lat, lon = epsg3857_to_wgs84(x_m, y_m)
    assert abs(lat - 52.1) < 1e-10 and abs(lon - 19.4) < 1e-10
    e1, n1 = epsg3857_to_epsg2180(*epsg2180_to_epsg3857(527400.0, 471500.0))
    assert abs(e1 - 527400.0) < 1e-4 and abs(n1 - 471500.0) < 1e-4


def test_quadkey_and_url() -> None:
    qk = lonlat_to_quadkey(19.34, 52.357, zoom=9)
    assert len(qk) == 9 and set(qk) <= {"0", "1", "2", "3"}
    assert aws_chm_cog_url(qk, use_s3_scheme=True) == f"s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/{qk}.tif"


# -----------------------------------------------------------------------------
# 2. TIFF / BigTIFF strip reader
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("predictor", [1, 2])
def test_deflate_strip_roundtrip(predictor: int) -> None:
    strip = np.random.default_rng(42).integers(0, 200, size=(32, 128), dtype=np.uint8)
    dec = decode_cog_deflate_strip(encode_cog_deflate_strip(strip, predictor), 32, 128, predictor)
    np.testing.assert_array_equal(dec, strip)


@pytest.mark.parametrize("bigtiff", [False, True])
def test_in_memory_window_read(bigtiff: bool) -> None:
    yy, xx = np.meshgrid(np.arange(96), np.arange(120), indexing="ij")
    raster = ((xx * 2 + yy) % 251).astype(np.uint8)
    buf = build_synthetic_cog_bytes(raster, rows_per_strip=24, bigtiff=bigtiff)
    meta = parse_minimal_tiff_ifd(buf)
    assert meta["bigtiff"] is bigtiff and meta["width"] == 120 and meta["height"] == 96 and len(meta["strip_offsets"]) == 4
    np.testing.assert_array_equal(read_cog_window_from_bytes(buf, 15, 62, 10, 95), raster[15:62, 10:95])


class _BytesReader:
    """Stands in for HTTPRangeReader on an in-memory file."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bytes_downloaded = 0

    def read(self, offset: int, n: int) -> bytes:
        self.bytes_downloaded += n
        return self.data[offset : offset + n]


def test_range_reader_reads_only_needed_strips_and_respects_cap() -> None:
    raster = np.random.default_rng(7).integers(0, 40, size=(400, 300), dtype=np.uint8)
    buf = build_synthetic_cog_bytes(raster, rows_per_strip=1, bigtiff=True)
    reader = _BytesReader(buf)
    win, meta = read_remote_strip_window(reader, 100, 140, 50, 250, header_bytes=256)
    np.testing.assert_array_equal(win, raster[100:140, 50:250])
    assert meta["bytes_downloaded"] < len(buf) / 4
    with pytest.raises(ValueError):
        read_remote_strip_window(_BytesReader(buf), 0, 400, 0, 300, max_download_bytes=1000, header_bytes=256)


def test_cached_chm_window_and_fence_clearing() -> None:
    chm = load_chm_window(CHM_CACHE)
    assert 0.6 < chm.pixel_size_m < 0.8
    assert chm.source["licence"].startswith("CC BY 4.0")
    lay = build_layout(*PipelineConfig().plant_origin_local_m)
    cleared = clear_canopy_inside_fence(chm, lay["fence"])
    f = lay["fence"].iloc[0]
    ix = (chm.x_local_m >= f["x_min_m"]) & (chm.x_local_m <= f["x_max_m"])
    iy = (chm.y_local_m >= f["y_min_m"]) & (chm.y_local_m <= f["y_max_m"])
    assert cleared[np.ix_(iy, ix)].max() == 0.0
    # Outside the fence the canopy is untouched and the window contains real tall trees
    assert np.array_equal(cleared[~iy], chm.canopy_height_m[~iy])
    assert chm.canopy_height_m.max() > 15.0


# -----------------------------------------------------------------------------
# 3. Weather and geometry
# -----------------------------------------------------------------------------
def test_solar_position_and_clearsky_properties() -> None:
    ts = pd.DatetimeIndex(["2025-09-14 06:00", "2025-09-14 10:30", "2025-09-14 15:00"], tz="UTC")
    sol = solar_position(ts, 52.36, 19.34)
    az = sol["solar_azim_deg"].to_numpy()
    assert az[0] < 120.0 < 160.0 < az[1] < 200.0 < az[2]
    assert sol["solar_elev_deg"].iloc[1] == sol["solar_elev_deg"].max()
    ghi = haurwitz_clearsky_ghi(np.array([0.0, 40.0, 80.0, 95.0]))
    assert ghi[0] > ghi[1] > ghi[2] > 0.0 == ghi[3]


def test_flat_backtracking_never_self_shades_on_flat_terrain() -> None:
    theta = np.linspace(-89.0, 89.0, 357)
    rot = backtracking_rotation_deg(theta, GCR, 0.0, 55.0)
    w = row_shaded_fraction(theta, rot, np.zeros_like(theta), 6.5, 2.384)
    assert np.all(w < 1e-9)


def test_cross_slope_shades_lower_row_only_towards_the_higher_side() -> None:
    theta = np.linspace(60.0, 85.0, 26)
    rot = backtracking_rotation_deg(theta, GCR, 0.0, 55.0)
    w_small = row_shaded_fraction(theta, rot, np.full_like(theta, 0.05), 6.5, 2.384)
    w_large = row_shaded_fraction(theta, rot, np.full_like(theta, 0.30), 6.5, 2.384)
    assert w_large.max() > 0.0 and np.all(w_large >= w_small)
    # The same terrain seen from the afternoon side: the sun-side neighbour is lower, so no shading
    assert np.all(row_shaded_fraction(-theta, -rot, np.full_like(theta, -0.30), 6.5, 2.384) == 0.0)


def test_slope_aware_backtracking_removes_uniform_slope_shading() -> None:
    slope = 0.0435
    beta = math.degrees(math.atan(slope))
    theta = np.linspace(-85.0, 85.0, 341)
    rot = backtracking_rotation_deg(theta, GCR, beta, 89.0)
    dz = np.where(theta >= 0.0, 6.5 * slope, -6.5 * slope)
    assert np.all(row_shaded_fraction(theta, rot, dz, 6.5, 2.384) < 1e-9)


def test_half_cut_module_factor_limits() -> None:
    q = 0.2
    assert half_cut_module_factor(0.0, q) == pytest.approx(1.0)
    assert half_cut_module_factor(1.0 / 24.0, q) == pytest.approx(0.5 * (1.0 + q))
    assert half_cut_module_factor(1.0, q) == pytest.approx(q)
    w = np.linspace(0.0, 1.0, 101)
    assert np.all(np.diff(half_cut_module_factor(w, q)) <= 1e-12)


def test_pile_fit_recovers_straight_tube() -> None:
    y = np.linspace(0.0, 64.6, 11)
    z_g = 118.0 + 0.015 * y
    fit = fit_tracker_pile_axis(y, z_g, z_g + 1.55)
    assert fit.slope_ns_pct == pytest.approx(1.5, abs=1e-9)
    assert fit.pile_rms_mm == pytest.approx(0.0, abs=1e-6)
    assert fit.hub_height_mean_m == pytest.approx(1.55)


def test_pile_survey_recovers_its_inputs() -> None:
    lay = build_layout(0.0, 0.0)
    piles, trackers, summary = build_pile_survey(lay)
    layout = LayoutSpec()
    n_tr = layout.block_rows * layout.block_columns * layout.tracker_columns_per_block * layout.trackers_per_column
    assert len(trackers) == n_tr and len(piles) == n_tr * layout.piles_per_tracker
    spec = {t.block_id: t for t in DEFAULT_TERRAIN}
    n = layout.piles_per_tracker
    for _, r in summary.iterrows():
        t = spec[r["block_id"]]
        assert r["mean_slope_ew_pct"] == pytest.approx(t.ew_slope_pct, abs=0.15)
        # OLS residual RMS of i.i.d. errors is sigma * sqrt((n - 2) / n) on average
        assert r["pile_rms_mm"] == pytest.approx(t.pile_sigma_mm * math.sqrt((n - 2) / n), rel=0.15)


# -----------------------------------------------------------------------------
# 4. Raycasting and electrical models
# -----------------------------------------------------------------------------
def _wall_canopy(height: float, x_wall: float, size: int = 400, px: float = 1.0) -> np.ndarray:
    canopy = np.zeros((size, size))
    canopy[:, int(x_wall / px):] = height
    return canopy


def test_wall_raycast_matches_analytic_straight_edge() -> None:
    h, x_wall, px = 18.0, 230.0, 1.0
    canopy = _wall_canopy(h, x_wall, px=px)
    z = 1.55
    xs = np.arange(150.0, 228.0, 6.5)
    ys = np.full_like(xs, 200.0)
    for az, el in [(95.0, 6.0), (110.0, 12.0), (130.0, 20.0), (250.0, 8.0)]:
        hits = raycast_canopy_hits(canopy, px, xs, ys, np.full_like(xs, z), az, el)
        sin_az = math.sin(math.radians(az))
        analytic = (sin_az > 0) & ((x_wall - xs) / max(sin_az, 1e-9) * math.tan(math.radians(el)) < h - z)
        # Pixel quantisation can flip points within one pixel of the shadow edge only
        edge = np.abs((x_wall - xs) - (h - z) * sin_az / math.tan(math.radians(el))) < 2.0 * px
        assert np.array_equal(hits[~edge], analytic[~edge])
    morning = raycast_canopy_hits(canopy, px, xs, ys, np.full_like(xs, z), 100.0, 10.0).sum()
    taller = raycast_canopy_hits(_wall_canopy(h + 5.0, x_wall), px, xs, ys, np.full_like(xs, z), 100.0, 10.0).sum()
    assert taller >= morning > 0


def test_coarse_pruning_does_not_change_hits() -> None:
    rng = np.random.default_rng(3)
    canopy = np.where(rng.random((300, 300)) < 0.05, rng.uniform(3.0, 25.0, (300, 300)), 0.0)
    px = 0.73
    x, y = rng.uniform(20.0, 200.0, 2000), rng.uniform(20.0, 200.0, 2000)
    z = rng.uniform(0.5, 2.5, 2000)
    co = coarse_canopy_max(canopy)
    for az, el in [(90.0, 3.0), (135.0, 15.0), (200.0, 30.0), (280.0, 7.0)]:
        a = raycast_canopy_hits(canopy, px, x, y, z, az, el)
        b = raycast_canopy_hits(canopy, px, x, y, z, az, el, coarse=co)
        assert np.array_equal(a, b)


def test_bypass_step_rule_limits() -> None:
    k = np.array([0, 0, 28, 28, 6])
    k2 = np.array([0, 28, 28, 0, 0])
    ratio, cur_a, cur_b = bypass_step_pair(k, k2, np.full(5, 0.15), 28)
    assert ratio[0] == pytest.approx(1.0) and cur_a[0] == 1.0 and cur_b[0] == 1.0
    assert ratio[2] == pytest.approx(0.15)
    assert cur_a[3] == pytest.approx(0.15) and cur_b[3] == 1.0
    # Without beam there is nothing to drop out
    _, ca, cb = bypass_step_pair(k, k2, np.ones(5), 28)
    assert np.all(ca == 1.0) and np.all(cb == 1.0)


def test_iv_pair_solver_properties() -> None:
    module = ModuleSpec()
    n = 28
    ones = np.ones((1, n))
    assert solve_mppt_pairs(ones, ones, 800.0, module)["pair_ratio"][0] == pytest.approx(1.0, abs=2e-3)
    ratios, cur_b = [], []
    for k in range(0, n + 1, 4):
        m_b = np.ones((1, n))
        m_b[0, :k] = 0.15
        sol = solve_mppt_pairs(ones, m_b, 800.0, module)
        ratios.append(sol["pair_ratio"][0])
        cur_b.append(sol["i_b_rel"][0])
    assert np.all(np.diff(ratios) <= 1e-3)
    assert cur_b[0] > 0.95 and cur_b[-1] < 0.5
    m_b = np.ones((1, n))
    m_b[0, :20] = 0.98
    assert solve_mppt_pairs(ones, m_b, 800.0, module)["i_b_rel"][0] > 0.9


def test_straight_edge_sensitivity_monotonic() -> None:
    idx = pd.date_range("2025-09-14 04:00", "2025-09-14 16:00", freq="15min", tz="UTC")
    sol = solar_position(idx + pd.Timedelta(minutes=7.5), 52.36, 19.34)
    weather = sol.set_axis(idx)
    g = np.clip(800.0 * np.sin(np.deg2rad(weather["solar_elev_deg"].to_numpy())), 0.0, None) + 1.0
    poa = pd.DataFrame({"poa_total": g, "poa_diffuse": 0.2 * g}, index=idx)
    s = straight_edge_sensitivity(weather, poa, [10.0, 15.0, 20.0], [10.0, 30.0, 60.0])
    piv = s.pivot(index="tree_height_m", columns="setback_m", values="block_energy_loss_pct")
    assert np.all(np.diff(piv.to_numpy(), axis=0) >= 0.0)
    assert np.all(np.diff(piv.to_numpy(), axis=1) <= 0.0)


# -----------------------------------------------------------------------------
# 5. PR and scores
# -----------------------------------------------------------------------------
def test_iec61724_weather_corrected_pr_formula() -> None:
    g = np.array([800.0, 900.0, 1000.0, 30.0])
    t = np.array([30.0, 35.0, 40.0, 10.0])
    e = 7500.0 * (g / 1000.0) * (1.0 - 0.0034 * (t - 25.0)) * 0.25 * 0.9
    e[-1] = 0.0  # below the irradiance filter, must not count
    assert compute_iec61724_weather_corrected_pr(e, g, t, 7500.0) == pytest.approx(90.0, abs=1e-9)


def test_dropout_agreement_scores() -> None:
    obs = np.array([0, 0, 3, 10, 25, 0])
    perfect = dropout_agreement(obs, obs)
    assert perfect["r2"] == pytest.approx(1.0) and perfect["f1"] == pytest.approx(1.0)
    worse = dropout_agreement(np.array([0, 4, 0, 10, 5, 0]), obs)
    assert worse["r2"] < 1.0 and worse["fp"] == 1 and worse["fn"] == 1


def test_low_sun_rule_flags_only_low_eastern_clear_sun_on_edge_blocks() -> None:
    edge = np.array([True, False, True, True, True, True])
    elev = np.array([10.0, 10.0, 10.0, 30.0, 10.0, 19.9])
    azim = np.array([100.0, 100.0, 250.0, 100.0, 100.0, 179.0])
    beam = np.array([0.8, 0.8, 0.8, 0.8, 0.3, 0.51])
    flags = low_sun_dropout_rule(edge, elev, azim, beam, max_elev_deg=20.0, min_beam_share=0.5)
    # flagged: low clear eastern sun on edge blocks; not: other block, afternoon, high sun, diffuse sky
    assert flags.tolist() == [True, False, False, False, False, True]


# -----------------------------------------------------------------------------
# 6. Pipeline outputs and README consistency
# -----------------------------------------------------------------------------
def test_short_pipeline_run_is_internally_consistent(tmp_path: Path) -> None:
    cfg = replace(PipelineConfig(), campaign_start_local="2025-09-20", campaign_end_local="2025-09-21", run_sensitivity=False)
    out = run_pipeline(output_root=tmp_path, cfg=cfg, input_root=REPO_ROOT)
    p = out["headline"]["pac_plant"]
    wf = {s["step"]: s for s in out["waterfall"]}
    assert wf["Exclude canopy-shaded intervals"]["delta_pp"] == pytest.approx(p["pr_verified_pct"] - p["pr_raw_pct"])
    assert p["raw_vs_expected_pp"] == pytest.approx(p["pr_raw_pct"] - p["pr_expected_pct"])
    assert p["forest_loss_true_pp"] >= -1e-9 and p["row_loss_true_pp"] >= -1e-9
    # the true losses close the raw gap exactly, and the gap closed by the exclusion splits exactly into the two
    assert -p["raw_vs_expected_pp"] == pytest.approx(p["forest_loss_true_pp"] + p["row_loss_true_pp"], abs=1e-9)
    assert p["gap_closed_by_exclusion_pp"] == pytest.approx(p["gap_closed_canopy_pp"] + p["gap_closed_rows_pp"], abs=1e-9)
    assert p["pac_pass_canopy_corrected"] == (p["pr_raw_canopy_corrected_pct"] >= p["pac_threshold_raw_pct"])
    assert p["model_loss_sum_pp"] == pytest.approx(p["forest_loss_model_pp"] + p["row_loss_model_pp"])
    assert 0 <= p["verdicts_within_band"] <= p["verdicts_total"]
    blocks = pd.read_csv(tmp_path / "results" / "block_pac_summary.csv")
    assert (blocks["pr_raw_pct"] <= blocks["pr_expected_pct"] + 1e-6).all()
    split = blocks["gap_closed_canopy_pp"] + blocks["gap_closed_rows_pp"]
    assert np.allclose(blocks["gap_closed_by_exclusion_pp"], split, atol=1e-3)
    assert np.allclose(-blocks["raw_vs_expected_pp"], blocks["forest_loss_true_pp"] + blocks["row_loss_true_pp"], atol=1e-3)
    assert 0.0 <= out["headline"]["row_shading"]["morning_share_pct"] <= 100.0
    bl = out["headline"]["dropout_baseline"]
    assert bl["f1_grid_min"] <= bl["f1_grid_max"] and set(bl["edge_blocks"]) <= set(blocks["block_id"])
    df15 = pd.read_csv(tmp_path / "results" / "shading_15min_model_vs_scada.csv")
    assert (df15["scada_dropout_strings"] <= 112).all() and (df15["model_dropout_strings"] <= df15["model_shaded_strings"]).all()
    for name in ["chm_site_map.png", "dropouts_model_vs_scada.png", "pac_pr_reconciliation.png"]:
        assert (tmp_path / "docs" / "img" / name).stat().st_size > 10_000
    data = json.loads((tmp_path / "docs" / "data.js").read_text(encoding="utf-8")[len("window.DATA = "):].rstrip().rstrip(";"))
    assert data["headline"]["pac_plant"]["pr_raw_pct"] == pytest.approx(p["pr_raw_pct"])


def test_readme_and_dashboard_match_committed_results() -> None:
    results = REPO_ROOT / "results"
    expected = render_sections(results)
    actual = readme_sections(REPO_ROOT / "README.md")
    assert set(expected) <= set(actual)
    for name, md in expected.items():
        assert actual[name] == md, f"README section '{name}' is out of date; rerun python -m pv_canopy_pac"
    ver = json.loads((results / "verification.json").read_text(encoding="utf-8"))
    data = json.loads((REPO_ROOT / "docs" / "data.js").read_text(encoding="utf-8")[len("window.DATA = "):].rstrip().rstrip(";"))
    assert data["headline"] == ver["headline"]
