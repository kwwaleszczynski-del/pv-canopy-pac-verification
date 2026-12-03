"""Driven-pile survey fitting, flat vs slope-aware backtracking, and row-to-row shading geometry on cross-slopes."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .plant_layout import (
    DEFAULT_TERRAIN,
    LayoutSpec,
    ModuleSpec,
    TerrainSpec,
    block_ground_z,
    module_centres_y,
)
from .plant_layout import (
    gcr as layout_gcr,
)
from .weather import poa_components, transverse_sun_angle_deg


@dataclass(frozen=True)
class TrackerPileFit:
    """Least-squares torque-tube axis z_axis(y) through the as-built pile tops of one tracker."""

    block_id: str
    tracker_id: str
    n_piles: int
    x_axis_m: float
    y_center_m: float
    z_ground_mean_m: float
    z_axis_center_m: float
    hub_height_mean_m: float
    min_clearance_m: float
    slope_ns_pct: float            # axial North-South torque-tube slope [%]
    pile_rms_mm: float             # RMS vertical pile-top residual from the straight torque-tube axis [mm]
    pile_max_abs_dev_mm: float     # max absolute vertical pile-top residual [mm]


def fit_tracker_pile_axis(
    y_piles_m: np.ndarray,
    z_ground_piles_m: np.ndarray,
    z_pile_tops_m: np.ndarray,
    block_id: str = "INV-1",
    tracker_id: str = "TR-01",
    x_axis_m: float = 0.0,
    module: ModuleSpec = ModuleSpec(),
    layout: LayoutSpec = LayoutSpec(),
) -> TrackerPileFit:
    """Fit z_axis(y) = z0 + s_ns * (y - y_mean) by ordinary least squares and summarise the pile residuals."""
    y = np.asarray(y_piles_m, dtype=float)
    z_g = np.asarray(z_ground_piles_m, dtype=float)
    z_top = np.asarray(z_pile_tops_m, dtype=float)
    if y.ndim != 1 or len(y) < 3 or len(y) != len(z_g) or len(y) != len(z_top):
        raise ValueError("Pile coordinate arrays must be 1D of equal length >= 3.")

    y_mean = float(np.mean(y))
    dy = y - y_mean
    denom = float(np.dot(dy, dy))
    if denom < 1e-9:
        raise ValueError("Pile y-coordinates must have non-zero spread.")

    s_ns = float(np.dot(dy, z_top - np.mean(z_top)) / denom)
    z_center = float(np.mean(z_top))
    residuals_mm = (z_top - (z_center + s_ns * dy)) * 1000.0

    hub_heights = z_top - z_g
    half_chord = 0.5 * module.length_m * math.sin(math.radians(layout.max_rotation_deg))
    return TrackerPileFit(
        block_id=block_id,
        tracker_id=tracker_id,
        n_piles=int(len(y)),
        x_axis_m=float(x_axis_m),
        y_center_m=y_mean,
        z_ground_mean_m=float(np.mean(z_g)),
        z_axis_center_m=z_center,
        hub_height_mean_m=float(np.mean(hub_heights)),
        min_clearance_m=float(np.min(hub_heights) - half_chord),
        slope_ns_pct=s_ns * 100.0,
        pile_rms_mm=float(np.sqrt(np.mean(residuals_mm**2))),
        pile_max_abs_dev_mm=float(np.max(np.abs(residuals_mm))),
    )


def backtracking_rotation_deg(
    theta_t_deg: np.ndarray,
    gcr: float,
    cross_slope_deg: float = 0.0,
    max_rotation_deg: float = 55.0,
) -> np.ndarray:
    """
    Tracker rotation [deg] (> 0 facing East) that avoids row-to-row shading on a uniform cross-slope.

    `cross_slope_deg` > 0 means the terrain rises towards East. With the sun-side neighbour higher by
    P tan(beta'), a row is shade-free while cos(phi' - theta') <= cos(theta' + beta') / (GCR cos beta'), where primes
    denote the problem mirrored onto the sun side (theta' = |theta_T|, beta' = beta * sign(theta_T)). The flat-terrain
    controller is the special case cross_slope_deg = 0.
    """
    theta = np.asarray(theta_t_deg, dtype=float)
    sgn = np.where(theta >= 0.0, 1.0, -1.0)
    th = np.deg2rad(np.abs(theta))
    beta = math.radians(cross_slope_deg) * sgn
    ratio = np.cos(th + beta) / (gcr * np.cos(beta))
    phi = np.where(ratio >= 1.0, th, th - np.arccos(np.clip(ratio, -1.0, 1.0)))
    return np.clip(sgn * np.rad2deg(phi), -max_rotation_deg, max_rotation_deg)


def row_shaded_fraction(
    theta_t_deg: np.ndarray,
    rotation_deg: np.ndarray,
    dz_sun_side_m: np.ndarray,
    pitch_m: float,
    width_m: float,
) -> np.ndarray:
    """
    Fraction of the collector width shaded by the sun-side neighbour row (2D, both rows at the same rotation).

    `dz_sun_side_m` is the torque-tube height of the neighbour towards the sun minus that of the shaded row.
    The neighbour's upper edge projects to u = (P cos theta' - dz sin theta') / cos(phi' - theta') - W/2 along the
    shaded collector, so the shaded width is W/2 - u.
    """
    theta = np.asarray(theta_t_deg, dtype=float)
    sgn = np.where(theta >= 0.0, 1.0, -1.0)
    th = np.deg2rad(np.abs(theta))
    phi = np.deg2rad(np.asarray(rotation_deg, dtype=float) * sgn)
    proj = (pitch_m * np.cos(th) - np.asarray(dz_sun_side_m, dtype=float) * np.sin(th)) / np.maximum(np.cos(phi - th), 1e-6)
    return np.clip((width_m - proj) / width_m, 0.0, 1.0)


def half_cut_module_factor(w_lower: np.ndarray, q: np.ndarray, n_half_cells: int = 24) -> np.ndarray:
    """
    Photocurrent factor of a 1P-portrait half-cut module whose lower edge is shaded over a width fraction `w_lower`.

    The lower and upper halves are wired in parallel and each is limited by its most shaded half-cell row. A shaded
    cell receives the fraction `q` of the plane-of-array irradiance (the diffuse share for row shading).
    """
    w = np.asarray(w_lower, dtype=float)
    q = np.asarray(q, dtype=float)
    f_low = 1.0 - (1.0 - q) * np.clip(n_half_cells * w, 0.0, 1.0)
    f_up = 1.0 - (1.0 - q) * np.clip(n_half_cells * (w - 0.5), 0.0, 1.0)
    return 0.5 * (f_low + f_up)


def build_pile_survey(
    layout_tables: dict[str, pd.DataFrame],
    terrain: tuple[TerrainSpec, ...] = DEFAULT_TERRAIN,
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
    seed: int = 61724,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Simulate an as-built pile survey (synthetic terrain + i.i.d. Gaussian pile-top errors) and fit every tracker.

    Returns (df_piles, df_trackers, df_block_summary). E-W cross-slopes are computed from the fitted axis heights of
    neighbouring tracker columns, not taken from the terrain inputs.
    """
    terrain_map = {t.block_id: t for t in terrain}
    blocks = layout_tables["blocks"].set_index("block_id")
    pile_rows, fits = [], []
    for b_idx, (block_id, grp) in enumerate(layout_tables["trackers"].groupby("block_id", sort=False)):
        t_spec = terrain_map[block_id]
        xc, yc = float(blocks.at[block_id, "x_centre_m"]), float(blocks.at[block_id, "y_centre_m"])
        rng = np.random.default_rng(seed + b_idx)
        for _, tr in grp.iterrows():
            y_p = np.linspace(tr["y_start_m"], tr["y_end_m"], layout.piles_per_tracker)
            x_p = np.full_like(y_p, tr["x_axis_m"])
            z_g = block_ground_z(t_spec, x_p, y_p, xc, yc)
            # Design pile tops lie on a straight tube line (least-squares fit to the ground) at hub height;
            # the as-built tops add an independent driving error per pile.
            design = np.polyval(np.polyfit(y_p, z_g, 1), y_p) + layout.hub_height_m
            z_top = design + rng.normal(0.0, t_spec.pile_sigma_mm / 1000.0, size=len(y_p))
            for i in range(len(y_p)):
                pile_rows.append(
                    {"block_id": block_id, "tracker_id": tr["tracker_id"], "pile_idx": i, "x_m": float(x_p[i]),
                     "y_m": float(y_p[i]), "z_ground_m": float(z_g[i]), "z_top_m": float(z_top[i])}
                )
            fit = fit_tracker_pile_axis(y_p, z_g, z_top, block_id, tr["tracker_id"], tr["x_axis_m"], module, layout)
            row = asdict(fit)
            row.update({"column_idx": int(tr["column_idx"]), "tracker_idx": int(tr["tracker_idx"])})
            fits.append(row)

    df_piles = pd.DataFrame(pile_rows)
    df_tr = pd.DataFrame(fits)
    east = df_tr.assign(column_idx=df_tr["column_idx"] - 1)[["block_id", "column_idx", "tracker_idx", "z_axis_center_m"]]
    df_tr = df_tr.merge(east.rename(columns={"z_axis_center_m": "z_axis_east_m"}), how="left",
                        on=["block_id", "column_idx", "tracker_idx"])
    df_tr["slope_ew_to_east_pct"] = (df_tr["z_axis_east_m"] - df_tr["z_axis_center_m"]) / layout.row_pitch_m * 100.0

    summary = []
    for block_id, sub in df_tr.groupby("block_id", sort=False):
        summary.append(
            {
                "block_id": block_id,
                "terrain_description": terrain_map[block_id].description,
                "n_trackers": int(len(sub)),
                "n_piles_total": int(sub["n_piles"].sum()),
                "mean_slope_ns_pct": round(float(sub["slope_ns_pct"].mean()), 2),
                "mean_slope_ew_pct": round(float(sub["slope_ew_to_east_pct"].mean()), 2),
                "max_abs_slope_ew_pct": round(float(sub["slope_ew_to_east_pct"].abs().max()), 2),
                "pile_rms_mm": round(float(sub["pile_rms_mm"].mean()), 1),
                "max_pile_dev_mm": round(float(sub["pile_max_abs_dev_mm"].max()), 1),
                "min_clearance_m": round(float(sub["min_clearance_m"].min()), 3),
            }
        )
    return df_piles, df_tr, pd.DataFrame(summary)


def tube_heights_at_modules(
    strings: pd.DataFrame,
    df_piles: pd.DataFrame,
    df_trackers: pd.DataFrame,
    use_fitted_axis: bool,
    layout: LayoutSpec = LayoutSpec(),
) -> np.ndarray:
    """
    Torque-tube height under every module centre, shape (n_strings, modules_per_string).

    `use_fitted_axis=False` interpolates the as-built pile tops (the physical tube); `True` evaluates each tracker's
    straight least-squares axis (what an analyst reconstructs from the survey).
    """
    y_mod = module_centres_y(strings, layout)
    out = np.empty_like(y_mod)
    piles = {k: g.sort_values("pile_idx") for k, g in df_piles.groupby("tracker_id")}
    fits = df_trackers.set_index("tracker_id")
    for i, tr_id in enumerate(strings["tracker_id"].to_numpy()):
        if use_fitted_axis:
            f = fits.loc[tr_id]
            out[i] = f["z_axis_center_m"] + f["slope_ns_pct"] / 100.0 * (y_mod[i] - f["y_center_m"])
        else:
            p = piles[tr_id]
            out[i] = np.interp(y_mod[i], p["y_m"].to_numpy(), p["z_top_m"].to_numpy())
    return out


def neighbour_dz(strings: pd.DataFrame, z_tube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Height of the East and West neighbour tube minus the own tube for every module, NaN where there is no neighbour.

    Neighbours are the adjacent tracker columns of the same block at the same N-S module position.
    """
    key = strings[["block_id", "column_idx"]].copy()
    key["pos"] = strings.groupby(["block_id", "column_idx"]).cumcount()
    lookup = {(b, c, p): i for i, (b, c, p) in enumerate(key.itertuples(index=False, name=None))}
    east = np.full(len(strings), -1)
    west = np.full(len(strings), -1)
    for i, (b, c, p) in enumerate(key.itertuples(index=False, name=None)):
        east[i] = lookup.get((b, c + 1, p), -1)
        west[i] = lookup.get((b, c - 1, p), -1)
    dz_e = np.where(east[:, None] >= 0, z_tube[east] - z_tube, np.nan)
    dz_w = np.where(west[:, None] >= 0, z_tube[west] - z_tube, np.nan)
    return dz_e, dz_w


def module_row_shading(
    theta_t_deg: np.ndarray,
    rotation_deg: np.ndarray,
    dz_east: np.ndarray,
    dz_west: np.ndarray,
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
) -> np.ndarray:
    """Shaded width fraction of every module (n_t, n_strings, n_modules) from its sun-side neighbour row."""
    th = np.asarray(theta_t_deg, dtype=float)[:, None, None]
    rot = np.asarray(rotation_deg, dtype=float)[:, None, None]
    dz = np.where(th >= 0.0, dz_east[None, :, :], dz_west[None, :, :])
    w = row_shaded_fraction(th, rot, np.nan_to_num(dz, nan=-1e3), layout.row_pitch_m, module.length_m)
    return np.where(np.isnan(dz), 0.0, w)


def tracker_poa_table(
    weather: pd.DataFrame,
    cross_slope_deg: float = 0.0,
    albedo: float = 0.20,
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
) -> pd.DataFrame:
    """Tracker rotation (backtracking for the given cross-slope) and plane-of-array components per interval."""
    theta_t = transverse_sun_angle_deg(weather["solar_zenith_deg"].to_numpy(), weather["solar_azim_deg"].to_numpy())
    up = weather["solar_elev_deg"].to_numpy() > 0.0
    rot = np.where(up, backtracking_rotation_deg(theta_t, layout_gcr(layout, module), cross_slope_deg, layout.max_rotation_deg), 0.0)
    c = poa_components(weather["ghi_wm2"].to_numpy(), weather["dhi_wm2"].to_numpy(), weather["dni_wm2"].to_numpy(),
                       weather["solar_zenith_deg"].to_numpy(), weather["solar_azim_deg"].to_numpy(), rot, albedo)
    diffuse = c["sky_diffuse"] + c["ground"]
    return pd.DataFrame(
        {
            "theta_t_deg": theta_t,
            "rotation_deg": rot,
            "poa_beam": c["beam"],
            "poa_diffuse": diffuse,
            "poa_total": c["beam"] + diffuse,
            "aoi_deg": c["aoi_deg"],
        },
        index=weather.index,
    )


def estimate_row_shading_loss(
    strings: pd.DataFrame,
    z_fit_modules: np.ndarray,
    weather: pd.DataFrame,
    valid: np.ndarray,
    albedo: float = 0.20,
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
) -> pd.DataFrame:
    """
    Analysis estimate of row-to-row shading per block from the fitted torque-tube axes.

    For the as-built flat-terrain controller and for a counterfactual slope-aware controller (using the block's mean
    fitted cross-slope), the block's mean half-cut module factor is averaged linearly over all modules (no I-V curve)
    and weighted by plane-of-array irradiance over the `valid` intervals. Returns relative energy losses in %.
    """
    dz_e, dz_w = neighbour_dz(strings, z_fit_modules)
    poa_flat = tracker_poa_table(weather, 0.0, albedo, layout, module)
    rows = []
    for block_id in dict.fromkeys(strings["block_id"]):
        sel = (strings["block_id"] == block_id).to_numpy()
        slope_pct = float(np.nanmean(dz_e[sel]) / layout.row_pitch_m * 100.0)
        beta_deg = math.degrees(math.atan(slope_pct / 100.0))
        poa_sa = tracker_poa_table(weather, beta_deg, albedo, layout, module)
        energy = {}
        for name, p in (("flat", poa_flat), ("slope_aware", poa_sa)):
            g = p["poa_total"].to_numpy()
            q = np.where(g > 0.0, p["poa_diffuse"].to_numpy() / np.maximum(g, 1e-9), 1.0)
            w = module_row_shading(p["theta_t_deg"].to_numpy(), p["rotation_deg"].to_numpy(), dz_e[sel], dz_w[sel], layout, module)
            m_bar = half_cut_module_factor(w, q[:, None, None], module.half_cells_along_length).mean(axis=(1, 2))
            energy[name] = float(np.sum((g * m_bar)[valid]))
            energy[name + "_unshaded"] = float(np.sum(g[valid]))
        rows.append(
            {
                "block_id": block_id,
                "fitted_cross_slope_pct": slope_pct,
                "model_row_loss_pct": (1.0 - energy["flat"] / energy["flat_unshaded"]) * 100.0,
                "model_slope_aware_gain_pct": (energy["slope_aware"] / energy["flat"] - 1.0) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def default_gcr() -> float:
    return layout_gcr(LayoutSpec(), ModuleSpec())
