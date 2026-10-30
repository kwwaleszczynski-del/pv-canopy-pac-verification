"""Analysis model: canopy height map shadow raycaster, simple bypass-step dropout rule and straight-edge sensitivity.

This is the model an engineer would run on the CHM and the survey. It is deliberately simpler than the synthetic
plant in `scada_simulator.py`: opaque crowns, the CHM taken at face value, points on the torque-tube axis only,
and a closed-form string dropout rule instead of an I-V curve.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .chm_cog_reader import CHMWindow
from .plant_layout import LayoutSpec, ModuleSpec


@dataclass(frozen=True)
class AnalysisSpec:
    samples_per_string: int = 14     # axis points per string (one per two modules)
    min_canopy_m: float = 2.0        # CHM pixels below this height are treated as open ground
    max_ray_m: float = 400.0
    scada_dropout_ratio: float = 0.5  # same SCADA rule as the plant: current < ratio x block P90 string current


def clear_canopy_inside_fence(chm: CHMWindow, fence: pd.DataFrame) -> np.ndarray:
    """Canopy raster with vegetation inside the plant fence removed (cleared during construction)."""
    canopy = chm.canopy_height_m.copy()
    f = fence.iloc[0]
    x, y = chm.x_local_m, chm.y_local_m
    ix = (x >= f["x_min_m"]) & (x <= f["x_max_m"])
    iy = (y >= f["y_min_m"]) & (y <= f["y_max_m"])
    canopy[np.ix_(iy, ix)] = 0.0
    return canopy


def coarse_canopy_max(canopy: np.ndarray, factor: int = 8) -> np.ndarray:
    """Max-pooled canopy on `factor` x `factor` cells, dilated by one cell (a conservative bound for ray pruning)."""
    ny, nx = canopy.shape
    pad = np.zeros((-(-ny // factor) * factor, -(-nx // factor) * factor))
    pad[:ny, :nx] = canopy
    pooled = pad.reshape(pad.shape[0] // factor, factor, pad.shape[1] // factor, factor).max(axis=(1, 3))
    p = np.pad(pooled, 1)
    return np.max([p[1 + i : p.shape[0] - 1 + i, 1 + j : p.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)


def _march(height: np.ndarray, cell_m: float, px, py, pz, dx, dy, tan_e, steps, slack_m, min_canopy_m) -> np.ndarray:
    ny, nx = height.shape
    hit = np.zeros(len(px), dtype=bool)
    for d in np.array_split(steps, max(1, len(steps) // 48)):
        col = np.floor((px[:, None] + d[None, :] * dx) / cell_m).astype(np.int64)
        row = np.floor((py[:, None] + d[None, :] * dy) / cell_m).astype(np.int64)
        inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        h = np.where(inside, height[np.clip(row, 0, ny - 1), np.clip(col, 0, nx - 1)], 0.0)
        hit |= np.any((h > min_canopy_m) & (h > pz[:, None] + (d[None, :] - slack_m) * tan_e), axis=1)
    return hit


def raycast_canopy_hits(
    canopy: np.ndarray,
    pixel_size_m: float,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    sun_azim_deg: float,
    sun_elev_deg: float,
    min_canopy_m: float = 2.0,
    max_ray_m: float = 400.0,
    canopy_max_m: float | None = None,
    coarse: np.ndarray | None = None,
    coarse_factor: int = 8,
) -> np.ndarray:
    """
    True where the ray from (px, py, pz) towards the sun passes below the canopy top somewhere along its path.

    Heights are relative to the flat ground datum of the canopy raster; the ray is marched in steps of one pixel.
    When `coarse` (from `coarse_canopy_max`) is given, a conservative coarse march first discards points whose ray
    cannot meet any canopy, and only the remaining points are marched at full resolution.
    """
    px, py, pz = np.asarray(px, dtype=float), np.asarray(py, dtype=float), np.asarray(pz, dtype=float)
    n = len(px)
    hit = np.zeros(n, dtype=bool)
    if sun_elev_deg <= 0.0 or n == 0:
        return hit
    h_max = float(canopy.max()) if canopy_max_m is None else canopy_max_m
    tan_e = math.tan(math.radians(sun_elev_deg))
    d_max = min(max_ray_m, (h_max - float(np.min(pz))) / tan_e)
    if d_max < pixel_size_m:
        return hit
    dx, dy = math.sin(math.radians(sun_azim_deg)), math.cos(math.radians(sun_azim_deg))
    cand = np.arange(n)
    if coarse is not None:
        cell = coarse_factor * pixel_size_m
        c_steps = np.arange(0.0, d_max + cell, cell)
        maybe = _march(coarse, cell, px, py, pz, dx, dy, tan_e, c_steps, 0.5 * cell, min_canopy_m)
        cand = np.nonzero(maybe)[0]
        if len(cand) == 0:
            return hit
    steps = np.arange(pixel_size_m, d_max + pixel_size_m, pixel_size_m)
    hit[cand] = _march(canopy, pixel_size_m, px[cand], py[cand], pz[cand], dx, dy, tan_e, steps, 0.0, min_canopy_m)
    return hit


def nearest_canopy_distance_m(canopy: np.ndarray, pixel_size_m: float, x0: float, x1: float, y0: float, y1: float,
                              min_canopy_m: float = 2.0) -> float:
    """Shortest horizontal distance from the rectangle [x0, x1] x [y0, y1] to any canopy pixel above `min_canopy_m`."""
    rows, cols = np.nonzero(canopy > min_canopy_m)
    if len(rows) == 0:
        return math.inf
    x = (cols + 0.5) * pixel_size_m
    y = (rows + 0.5) * pixel_size_m
    ddx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
    ddy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
    return float(np.min(np.hypot(ddx, ddy)))


def bypass_step_pair(k_a: np.ndarray, k_b: np.ndarray, q: np.ndarray, n_modules: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Closed-form operating point of two parallel strings on one MPPT with k_a / k_b fully shaded modules.

    Candidate voltages are (N - j) / N of the unshaded MPP voltage for j in {0, k_a, k_b}; at each, a string carries
    full current if it can bypass all its shaded modules (k <= j) and the shaded-module current q otherwise. The global
    MPPT picks the best candidate (ties go to the higher voltage). Returns (pair power ratio, current_a, current_b)
    with string currents relative to the unshaded MPP current.
    """
    k_a = np.asarray(k_a)
    k_b = np.asarray(k_b)
    q = np.broadcast_to(np.asarray(q, dtype=float), k_a.shape)
    best_p = np.full(k_a.shape, -1.0)
    best_j = np.zeros(k_a.shape)
    for j in (np.zeros_like(k_a), np.minimum(k_a, k_b), np.maximum(k_a, k_b)):
        cur = np.where(k_a <= j, 1.0, q) + np.where(k_b <= j, 1.0, q)
        p = (n_modules - j) / n_modules * cur
        better = p > best_p + 1e-12
        best_p = np.where(better, p, best_p)
        best_j = np.where(better, j, best_j)
    cur_a = np.where(k_a > best_j, q, 1.0)
    cur_b = np.where(k_b > best_j, q, 1.0)
    return best_p / 2.0, cur_a, cur_b


def scada_dropouts(currents: np.ndarray, ratio: float) -> np.ndarray:
    """SCADA dropout flag: string current below `ratio` x the 90th-percentile string current of its block."""
    ref = np.percentile(currents, 90)
    return currents < ratio * ref if ref > 0.0 else np.zeros(len(currents), dtype=bool)


def string_sample_points(strings: pd.DataFrame, z_axis_modules: np.ndarray, spec: AnalysisSpec,
                         layout: LayoutSpec = LayoutSpec()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axis sample points (n_strings, samples) at the centres of consecutive module groups."""
    n_s = spec.samples_per_string
    per = layout.modules_per_string // n_s
    x = np.repeat(strings["x_axis_m"].to_numpy()[:, None], n_s, axis=1)
    y = strings["y_start_m"].to_numpy()[:, None] + (np.arange(n_s)[None, :] + 0.5) * per * layout.module_pitch_m
    z = z_axis_modules.reshape(len(strings), n_s, per).mean(axis=2)
    return x, y, z


def analyse_forest_shading(
    canopy: np.ndarray,
    pixel_size_m: float,
    strings: pd.DataFrame,
    z_axis_modules: np.ndarray,
    weather: pd.DataFrame,
    poa: pd.DataFrame,
    spec: AnalysisSpec = AnalysisSpec(),
    layout: LayoutSpec = LayoutSpec(),
    block_reach_m: dict[str, float] | None = None,
    min_poa_wm2: float = 30.0,
) -> pd.DataFrame:
    """
    Raycast every string's axis samples against the CHM at every interval and apply the bypass-step dropout rule.

    Returns one row per (interval, block): shaded strings (any sample behind canopy), predicted dropout strings and
    the predicted block power ratio relative to unshaded. Intervals below `min_poa_wm2` (all of them under the PR
    filter) are not raycast.
    """
    x, y, z = string_sample_points(strings, z_axis_modules, spec, layout)
    blocks = strings["block_id"].to_numpy()
    block_ids = list(dict.fromkeys(blocks))
    pair_index = strings.groupby("mppt_id").cumcount().to_numpy()
    h_max = float(canopy.max())
    coarse = coarse_canopy_max(canopy)
    records = []
    for t, w in weather.iterrows():
        elev, azim = float(w["solar_elev_deg"]), float(w["solar_azim_deg"])
        g = float(poa.at[t, "poa_total"])
        q = float(poa.at[t, "poa_diffuse"]) / g if g > 0.0 else 1.0
        frac = np.zeros(len(strings))
        if elev > 0.0 and g >= min_poa_wm2:
            d_reach = (h_max - float(z.min())) / math.tan(math.radians(elev))
            active = np.array([block_reach_m is None or block_reach_m[b] <= d_reach for b in blocks])
            if active.any():
                hits = raycast_canopy_hits(canopy, pixel_size_m, x[active].ravel(), y[active].ravel(), z[active].ravel(),
                                           azim, elev, spec.min_canopy_m, spec.max_ray_m, h_max, coarse)
                frac[active] = hits.reshape(-1, spec.samples_per_string).mean(axis=1)
        k = np.round(frac * layout.modules_per_string).astype(int)
        k_a, k_b = k[pair_index == 0], k[pair_index == 1]
        ratio, c_a, c_b = bypass_step_pair(k_a, k_b, q, layout.modules_per_string)
        cur = np.empty(len(strings))
        cur[pair_index == 0], cur[pair_index == 1] = c_a, c_b
        pair_block = blocks[pair_index == 0]
        for b in block_ids:
            sel = blocks == b
            drop = scada_dropouts(cur[sel], spec.scada_dropout_ratio)
            records.append(
                {
                    "interval_start_utc": t,
                    "block_id": b,
                    "model_shaded_strings": int((frac[sel] > 0.0).sum()),
                    "model_dropout_strings": int(drop.sum()),
                    "model_power_ratio": float(ratio[pair_block == b].mean()),
                }
            )
    return pd.DataFrame(records)


def footprint_snapshot(
    canopy: np.ndarray,
    pixel_size_m: float,
    strings: pd.DataFrame,
    z_axis_modules: np.ndarray,
    sun_elev_deg: float,
    sun_azim_deg: float,
    q: float,
    spec: AnalysisSpec = AnalysisSpec(),
    layout: LayoutSpec = LayoutSpec(),
) -> pd.DataFrame:
    """Per-string analysis state (shaded modules, dropout) at one sun position."""
    x, y, z = string_sample_points(strings, z_axis_modules, spec, layout)
    hits = raycast_canopy_hits(canopy, pixel_size_m, x.ravel(), y.ravel(), z.ravel(), sun_azim_deg, sun_elev_deg,
                               spec.min_canopy_m, spec.max_ray_m)
    frac = hits.reshape(-1, spec.samples_per_string).mean(axis=1)
    k = np.round(frac * layout.modules_per_string).astype(int)
    pair_index = strings.groupby("mppt_id").cumcount().to_numpy()
    _, c_a, c_b = bypass_step_pair(k[pair_index == 0], k[pair_index == 1], q, layout.modules_per_string)
    cur = np.empty(len(strings))
    cur[pair_index == 0], cur[pair_index == 1] = c_a, c_b
    drop = np.zeros(len(strings), dtype=bool)
    blocks = strings["block_id"].to_numpy()
    for b in dict.fromkeys(blocks):
        drop[blocks == b] = scada_dropouts(cur[blocks == b], spec.scada_dropout_ratio)
    out = strings[["block_id", "string_id", "x_axis_m", "y_start_m", "y_end_m"]].copy()
    out["shaded_modules"] = k
    out["dropout"] = drop
    return out


def straight_edge_sensitivity(
    weather: pd.DataFrame,
    poa: pd.DataFrame,
    tree_heights_m: list[float],
    setbacks_m: list[float],
    layout: LayoutSpec = LayoutSpec(),
) -> pd.DataFrame:
    """
    Energy loss of one block next to an idealised straight, infinitely long N-S forest edge east of it.

    For a vertical wall of height H at horizontal distance D east of a tracker axis (hub height h), the axis is shaded
    when the sun is in the East (sin(azimuth) > 0) and D tan(elevation) / sin(azimuth) < H - h. A shaded column has
    all its modules shaded, so with the bypass-step rule its strings deliver the shaded-module current q.
    Returns the loss as % of the block's unshaded energy for every (H, setback) pair.
    """
    elev = np.deg2rad(weather["solar_elev_deg"].to_numpy())
    sin_az = np.sin(np.deg2rad(weather["solar_azim_deg"].to_numpy()))
    g = poa["poa_total"].to_numpy()
    q = np.where(g > 0.0, poa["poa_diffuse"].to_numpy() / np.maximum(g, 1e-9), 1.0)
    up = (elev > 0.0) & (g > 0.0) & (sin_az > 0.0)
    cols = np.arange(layout.tracker_columns_per_block)
    rows = []
    for h in tree_heights_m:
        for sb in setbacks_m:
            dist = sb + (cols[-1] - cols) * layout.row_pitch_m
            reach = np.zeros_like(g)
            reach[up] = (h - layout.hub_height_m) * sin_az[up] / np.tan(elev[up])
            shaded_cols = (dist[None, :] < reach[:, None]).sum(axis=1)
            ratio = 1.0 - shaded_cols / len(cols) * (1.0 - q)
            loss = float(np.sum(g * (1.0 - ratio)) / np.sum(g)) * 100.0
            rows.append({"tree_height_m": h, "setback_m": sb, "block_energy_loss_pct": loss,
                         "max_shaded_columns": int(shaded_cols.max())})
    return pd.DataFrame(rows)
