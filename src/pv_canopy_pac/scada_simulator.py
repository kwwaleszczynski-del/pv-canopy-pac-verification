"""Synthetic plant ("truth") simulator that produces the 15-minute SCADA data the analysis model is tested against.

It differs from the analysis model on purpose:
- canopy = CHM + a spatially correlated height error field, with partially transparent crowns;
- every module is tested at its lower and upper edge on the rotated collector, using the as-built (pile-top) tube;
- strings follow a single-diode I-V model with module bypass diodes, and two strings share one global MPPT;
- row-to-row shading from the as-built piles and the flat-terrain backtracking controller acts at half-cell level;
- the SCADA side adds current and sensor noise and detects dropouts by comparing string currents.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .canopy_raycaster import coarse_canopy_max, raycast_canopy_hits, scada_dropouts
from .pile_slope_3d import half_cut_module_factor, row_shaded_fraction
from .plant_layout import LayoutSpec, ModuleSpec
from .weather import faiman_module_temperature, iam_ashrae


@dataclass(frozen=True)
class TruthSpec:
    """Assumptions of the synthetic plant and its SCADA. None of these values is fitted to a target."""

    canopy_error_sigma_m: float = 2.5       # assumed CHM height error (1 sigma), spatially correlated
    canopy_error_corr_m: float = 8.0        # Gaussian correlation length of that error
    crown_transmittance: float = 0.10       # share of beam passing through crowns (September, leaves on)
    min_canopy_m: float = 2.0
    soiling_loss: float = 0.010
    module_quality_lid_loss: float = 0.010
    dc_wiring_loss: float = 0.010
    module_mismatch_loss: float = 0.005
    inverter_efficiency: float = 0.985
    ac_loss: float = 0.010
    albedo: float = 0.20
    string_current_noise_rel: float = 0.01
    poa_sensor_noise_rel: float = 0.005
    tmod_sensor_noise_c: float = 0.5
    dropout_current_ratio: float = 0.5      # SCADA flag: string current < ratio x block P90 string current
    seed: int = 20250908

    @property
    def dc_chain(self) -> float:
        return (1 - self.soiling_loss) * (1 - self.module_quality_lid_loss) * (1 - self.dc_wiring_loss) * (1 - self.module_mismatch_loss)

    @property
    def ac_chain(self) -> float:
        return self.inverter_efficiency * (1 - self.ac_loss)


def perturbed_canopy(canopy: np.ndarray, pixel_size_m: float, spec: TruthSpec) -> np.ndarray:
    """Add a Gaussian-correlated height error (FFT-smoothed white noise) to canopy pixels; open ground stays open."""
    rng = np.random.default_rng(spec.seed)
    noise = rng.standard_normal(canopy.shape)
    ky = np.fft.fftfreq(canopy.shape[0], d=pixel_size_m)
    kx = np.fft.rfftfreq(canopy.shape[1], d=pixel_size_m)
    kernel = np.exp(-2.0 * (math.pi * spec.canopy_error_corr_m) ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    field = np.fft.irfft2(np.fft.rfft2(noise) * kernel, s=canopy.shape)
    field *= spec.canopy_error_sigma_m / field.std()
    return np.where(canopy > spec.min_canopy_m, np.clip(canopy + field, 0.0, None), canopy)


def single_diode_params(module: ModuleSpec) -> tuple[float, float]:
    """Modified ideality voltage a [V] and saturation current I0 [A] of an ideal single-diode model matching Voc, Vmp."""
    lo, hi = 0.5, 10.0
    for _ in range(80):  # bisection on Voc - Vmp = a ln(1 + Vmp / a)
        a = 0.5 * (lo + hi)
        if a * math.log(1.0 + module.v_mp_v / a) < module.v_oc_v - module.v_mp_v:
            lo = a
        else:
            hi = a
    a = 0.5 * (lo + hi)
    return a, module.i_sc_a / (math.exp(module.v_oc_v / a) - 1.0)


def _batched_interp(xq: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Row-wise np.interp for xp increasing along axis 1 (xq shared by all rows)."""
    n, m = xp.shape
    span = float(np.max(xp) - np.min(xp)) + 1.0
    off = np.arange(n)[:, None] * span * 2.0
    flat_xp = (xp + off).ravel()
    q = (xq[None, :] + off).ravel()
    idx = np.clip(np.searchsorted(flat_xp, q), 1, n * m - 1).reshape(n, -1)
    idx = np.clip(idx, np.arange(n)[:, None] * m + 1, np.arange(n)[:, None] * m + m - 1)
    x0, x1 = flat_xp[idx - 1], flat_xp[idx]
    f0, f1 = fp.ravel()[idx - 1], fp.ravel()[idx]
    t = np.clip((q.reshape(n, -1) - x0) / np.maximum(x1 - x0, 1e-12), 0.0, 1.0)
    return f0 + t * (f1 - f0)


def solve_mppt_pairs(m_a: np.ndarray, m_b: np.ndarray, g_wm2: float, module: ModuleSpec, n_grid: int = 400) -> dict[str, np.ndarray]:
    """
    Global maximum power point of pairs of parallel strings with per-module photocurrent factors m (n_pairs, N).

    Each module follows the ideal single-diode curve V(I) = a ln((m I_L - I) / I0 + 1) and is clamped to the bypass
    voltage once the string current exceeds its photocurrent. Returns the pair power ratio relative to an unshaded
    pair and both string currents relative to the unshaded string MPP current.
    """
    a, i0 = single_diode_params(module)
    i_l = module.i_sc_a * g_wm2 / 1000.0
    cur = np.linspace(0.0, i_l * 0.9999, n_grid)

    def string_v(m: np.ndarray) -> np.ndarray:
        il_m = m[:, :, None] * i_l
        arg = (il_m - cur[None, None, :]) / i0 + 1.0
        v_mod = np.where(cur[None, None, :] < il_m, a * np.log(np.maximum(arg, 1.0)), -module.v_bypass_module_v)
        return v_mod.sum(axis=1)

    v_a, v_b = string_v(m_a), string_v(m_b)
    n_mod = m_a.shape[1]
    v_ref = n_mod * a * np.log((i_l - cur) / i0 + 1.0)
    p_ref_string = float(np.max(v_ref * cur))
    i_mp_ref = float(cur[np.argmax(v_ref * cur)])

    v_grid = np.linspace(0.0, float(v_ref[0]), 2 * n_grid)
    i_a = _batched_interp(v_grid, v_a[:, ::-1], np.broadcast_to(cur[::-1], v_a.shape))
    i_b = _batched_interp(v_grid, v_b[:, ::-1], np.broadcast_to(cur[::-1], v_b.shape))
    # Voltages above a string's open-circuit voltage give zero current
    i_a = np.where(v_grid[None, :] > v_a[:, :1], 0.0, i_a)
    i_b = np.where(v_grid[None, :] > v_b[:, :1], 0.0, i_b)
    p = v_grid[None, :] * (i_a + i_b)
    k = np.argmax(p, axis=1)
    rows = np.arange(len(k))
    return {
        "pair_ratio": p[rows, k] / (2.0 * p_ref_string),
        "i_a_rel": i_a[rows, k] / i_mp_ref,
        "i_b_rel": i_b[rows, k] / i_mp_ref,
    }


def module_edge_points(x_axis: np.ndarray, z_tube: np.ndarray, rotation_deg: float, width_m: float) -> tuple[np.ndarray, ...]:
    """(x_low, z_low, x_up, z_up) of the lower and upper collector edges for a rotation (> 0 = facing East)."""
    r = math.radians(rotation_deg)
    e = 1.0 if rotation_deg >= 0.0 else -1.0
    half = 0.5 * width_m
    x_low = x_axis + e * half * math.cos(r)
    x_up = x_axis - e * half * math.cos(r)
    dz = half * abs(math.sin(r))
    return x_low, z_tube - dz, x_up, z_tube + dz


def simulate_plant(
    canopy_true: np.ndarray | None,
    pixel_size_m: float,
    strings: pd.DataFrame,
    z_tube_modules: np.ndarray,
    dz_east: np.ndarray,
    dz_west: np.ndarray,
    weather: pd.DataFrame,
    poa: pd.DataFrame,
    p_dc_block_kwp: float,
    spec: TruthSpec = TruthSpec(),
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
    row_shading: bool = True,
    block_reach_m: dict[str, float] | None = None,
    min_poa_wm2: float = 30.0,
) -> pd.DataFrame:
    """
    Simulate every block of the synthetic plant at 15-minute resolution.

    Returns one row per (interval, block) with AC energy, the number of strings whose true current collapsed, the
    SCADA-detected dropout count, and the true forest/row shading power ratios. `canopy_true=None` and
    `row_shading=False` give the design model (no off-site canopy, no row-to-row shading). Shading is not
    evaluated below `min_poa_wm2` (all such intervals fall under the PR irradiance filter).
    """
    rng = np.random.default_rng(spec.seed + 1)
    blocks = strings["block_id"].to_numpy()
    block_ids = list(dict.fromkeys(blocks))
    pair_index = strings.groupby("mppt_id").cumcount().to_numpy()
    a_idx, b_idx = np.nonzero(pair_index == 0)[0], np.nonzero(pair_index == 1)[0]
    n_s, n_m = z_tube_modules.shape
    x_axis = np.repeat(strings["x_axis_m"].to_numpy()[:, None], n_m, axis=1)
    y_mod = strings["y_start_m"].to_numpy()[:, None] + (np.arange(n_m)[None, :] + 0.5) * layout.module_pitch_m
    h_max = float(canopy_true.max()) if canopy_true is not None else 0.0
    coarse = coarse_canopy_max(canopy_true) if canopy_true is not None else None

    records = []
    for t, w in weather.iterrows():
        elev, azim = float(w["solar_elev_deg"]), float(w["solar_azim_deg"])
        rot = float(poa.at[t, "rotation_deg"])
        theta_t = float(poa.at[t, "theta_t_deg"])
        g_tot = float(poa.at[t, "poa_total"])
        beam = float(poa.at[t, "poa_beam"])
        diffuse = float(poa.at[t, "poa_diffuse"])
        g_eff = beam * float(iam_ashrae(np.array([poa.at[t, "aoi_deg"]]))[0]) + diffuse
        t_mod = float(faiman_module_temperature(g_tot, w["t_air_c"], w["wind_ms"]))

        f_low = np.ones((n_s, n_m))
        f_up = np.ones((n_s, n_m))
        forest_any = np.zeros(n_s, dtype=bool)
        if g_tot >= min_poa_wm2 and elev > 0.0:
            q_forest = (diffuse + spec.crown_transmittance * beam) / g_tot
            if canopy_true is not None:
                d_reach = (h_max - float(z_tube_modules.min()) + 1.5) / math.tan(math.radians(elev))
                active = np.array([block_reach_m is None or block_reach_m[b] <= d_reach for b in blocks])
                if active.any():
                    xl, zl, xu, zu = module_edge_points(x_axis[active], z_tube_modules[active], rot, module.length_m)
                    ya = y_mod[active].ravel()
                    hit_l = raycast_canopy_hits(canopy_true, pixel_size_m, xl.ravel(), ya, zl.ravel(), azim, elev,
                                                spec.min_canopy_m, 400.0, h_max, coarse).reshape(-1, n_m)
                    hit_u = raycast_canopy_hits(canopy_true, pixel_size_m, xu.ravel(), ya, zu.ravel(), azim, elev,
                                                spec.min_canopy_m, 400.0, h_max, coarse).reshape(-1, n_m)
                    f_low[active] = np.where(hit_l, q_forest, 1.0)
                    f_up[active] = np.where(hit_u, q_forest, 1.0)
                    forest_any[active] = hit_l.any(axis=1) | hit_u.any(axis=1)
            if row_shading:
                q_row = diffuse / g_tot
                dz = dz_east if theta_t >= 0.0 else dz_west
                w_sh = np.where(np.isnan(dz), 0.0,
                                row_shaded_fraction(theta_t, rot, np.nan_to_num(dz, nan=-1e3), layout.row_pitch_m, module.length_m))
                n_h = module.half_cells_along_length
                f_low = np.minimum(f_low, 1.0 - (1.0 - q_row) * np.clip(n_h * w_sh, 0.0, 1.0))
                f_up = np.minimum(f_up, 1.0 - (1.0 - q_row) * np.clip(n_h * (w_sh - 0.5), 0.0, 1.0))

        m = 0.5 * (f_low + f_up)
        pair_ratio = np.ones(len(a_idx))
        i_rel = np.ones(n_s)
        shaded_pair = (m[a_idx] < 0.9999).any(axis=1) | (m[b_idx] < 0.9999).any(axis=1)
        if g_eff > 1.0 and shaded_pair.any():
            sol = solve_mppt_pairs(m[a_idx[shaded_pair]], m[b_idx[shaded_pair]], g_eff, module)
            pair_ratio[shaded_pair] = sol["pair_ratio"]
            i_rel[a_idx[shaded_pair]] = sol["i_a_rel"]
            i_rel[b_idx[shaded_pair]] = sol["i_b_rel"]

        i_meas = i_rel * (1.0 + spec.string_current_noise_rel * rng.standard_normal(n_s))
        temp_factor = 1.0 + module.gamma_p_per_c * (t_mod - 25.0)
        p_dc_unshaded = p_dc_block_kwp * g_eff / 1000.0 * temp_factor * spec.dc_chain
        pair_blocks = blocks[a_idx]
        for b in block_ids:
            sel = blocks == b
            ratio_b = float(pair_ratio[pair_blocks == b].mean())
            p_ac = max(p_dc_unshaded * ratio_b, 0.0) * spec.ac_chain
            live = g_eff > 1.0
            records.append(
                {
                    "interval_start_utc": t,
                    "block_id": b,
                    "e_ac_kwh": p_ac * 0.25,
                    "true_power_ratio": ratio_b,
                    "true_dropout_strings": int(scada_dropouts(i_rel[sel], spec.dropout_current_ratio).sum()) if live else 0,
                    "true_forest_shaded_strings": int(forest_any[sel].sum()),
                    "scada_dropout_strings": int(scada_dropouts(i_meas[sel], spec.dropout_current_ratio).sum()) if live else 0,
                    "t_mod_true_c": t_mod,
                }
            )
    return pd.DataFrame(records)


def sensor_readings(poa: pd.DataFrame, weather: pd.DataFrame, spec: TruthSpec = TruthSpec()) -> pd.DataFrame:
    """Reference-cell POA and module temperature as logged by SCADA (truth + independent Gaussian sensor noise)."""
    rng = np.random.default_rng(spec.seed + 2)
    g = poa["poa_total"].to_numpy()
    t_mod = faiman_module_temperature(g, weather["t_air_c"].to_numpy(), weather["wind_ms"].to_numpy())
    return pd.DataFrame(
        {
            "poa_meas_wm2": np.clip(g * (1.0 + spec.poa_sensor_noise_rel * rng.standard_normal(len(g))), 0.0, None),
            "t_mod_meas_c": t_mod + spec.tmod_sensor_noise_c * rng.standard_normal(len(g)),
        },
        index=poa.index,
    )
