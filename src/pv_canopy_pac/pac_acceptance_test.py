"""IEC 61724-1 temperature-corrected PR, design-model expectation, canopy-interval exclusion and loss attribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContractSpec:
    """PAC test terms of the hypothetical EPC contract (inputs, not results)."""

    min_poa_wm2: float = 50.0          # interval filter on the plane-of-array reference sensor
    t_ref_c: float = 25.0              # reference temperature of the temperature-corrected PR
    tolerance_rel: float = 0.02        # PAC passes if PR >= expected PR x (1 - tolerance)
    uncertainty_band_rel: float = 0.02  # illustrative PR uncertainty, not a contract term: flags verdicts this close to the threshold


def compute_iec61724_weather_corrected_pr(
    e_ac_kwh: np.ndarray,
    g_poa_wm2: np.ndarray,
    t_mod_c: np.ndarray,
    p_dc_kwp: float,
    t_ref_c: float = 25.0,
    gamma_p_per_c: float = -0.0034,
    dt_hours: float = 0.25,
    min_irradiance_wm2: float = 50.0,
) -> float:
    """
    Temperature-corrected Performance Ratio [%] over intervals with G_POA >= `min_irradiance_wm2`.

    PR_T = sum(E_AC) / sum(P_DC * (G_POA / 1000) * (1 + gamma_P * (T_mod - T_ref)) * dt) * 100
    """
    e_ac = np.asarray(e_ac_kwh, dtype=float)
    g_poa = np.asarray(g_poa_wm2, dtype=float)
    t_mod = np.asarray(t_mod_c, dtype=float)

    mask = g_poa >= min_irradiance_wm2
    if not np.any(mask):
        return 0.0
    temp_corr = 1.0 + gamma_p_per_c * (t_mod[mask] - t_ref_c)
    expected_ref_kwh = p_dc_kwp * (g_poa[mask] / 1000.0) * temp_corr * dt_hours
    denom = float(np.sum(expected_ref_kwh))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(e_ac[mask]) / denom * 100.0)


def _reference_kwh(sensors: pd.DataFrame, p_dc_kwp: float, gamma: float, contract: ContractSpec) -> np.ndarray:
    g = sensors["poa_meas_wm2"].to_numpy()
    t = sensors["t_mod_meas_c"].to_numpy()
    return p_dc_kwp * g / 1000.0 * (1.0 + gamma * (t - contract.t_ref_c)) * 0.25


def dropout_agreement(pred: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """R^2, MAE and interval classification scores (any dropout) of predicted vs observed dropout counts."""
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    b_pred, b_obs = pred >= 1, obs >= 1
    tp = int(np.sum(b_pred & b_obs))
    fp = int(np.sum(b_pred & ~b_obs))
    fn = int(np.sum(~b_pred & b_obs))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else (0.0 if fp + fn else float("nan"))
    return {
        "n_intervals": int(len(obs)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mae_strings": float(np.mean(np.abs(obs - pred))),
        "bias_strings": float(np.mean(pred - obs)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def low_sun_dropout_rule(
    edge_block: np.ndarray,
    solar_elev_deg: np.ndarray,
    solar_azim_deg: np.ndarray,
    beam_share: np.ndarray,
    max_elev_deg: float = 20.0,
    min_beam_share: float = 0.5,
) -> np.ndarray:
    """
    Baseline without ray tracing: predict a dropout on every forest-edge block whenever the sun is east of south, lower
    than `max_elev_deg` and the plane-of-array irradiance is mostly beam.
    """
    return (
        np.asarray(edge_block, dtype=bool)
        & (np.asarray(solar_azim_deg) < 180.0)
        & (np.asarray(solar_elev_deg) < max_elev_deg)
        & (np.asarray(beam_share) > min_beam_share)
    )


def run_pac_reconciliation(
    blocks: pd.DataFrame,
    sim_full: pd.DataFrame,
    sim_rows_only: pd.DataFrame,
    sim_design: pd.DataFrame,
    sensors: pd.DataFrame,
    analysis: pd.DataFrame,
    row_estimate: pd.DataFrame,
    gamma_p_per_c: float,
    contract: ContractSpec = ContractSpec(),
) -> dict:
    """
    Per-block and plant PAC reconciliation.

    - raw PR: synthetic SCADA energy over all valid intervals;
    - expected PR: design model (no off-site canopy, no row shading) over the same intervals;
    - verified PR: intervals in which the analysis raycaster puts any string of the block behind off-site canopy are
      removed from numerator and denominator, for both measured and expected PR;
    - modelled losses (analysis predictions from geometry and weather) are reported next to the true losses injected by the
      synthetic plant: true canopy loss = rows-only run minus full run (row shading present), true row loss = design run
      minus rows-only run (no canopy), so the two add up exactly to the raw gap to the expected PR;
    - the gap closed by the exclusion is split exactly into the canopy and row-shading loss it removes.
    """
    valid = sensors["poa_meas_wm2"].to_numpy() >= contract.min_poa_wm2

    def piv(df: pd.DataFrame, col: str) -> pd.DataFrame:
        return df.pivot(index="interval_start_utc", columns="block_id", values=col).reindex(sensors.index)

    tol, band = contract.tolerance_rel, contract.uncertainty_band_rel
    e_full, e_rows, e_design = piv(sim_full, "e_ac_kwh"), piv(sim_rows_only, "e_ac_kwh"), piv(sim_design, "e_ac_kwh")
    shaded = piv(analysis, "model_shaded_strings")
    model_ratio = piv(analysis, "model_power_ratio")
    row_est = row_estimate.set_index("block_id")

    rows = []
    sums = {k: 0.0 for k in ("ref", "full", "design", "ref_v", "full_v", "design_v", "rows", "model_forest", "forest", "forest_v", "rows_v")}
    for _, b in blocks.iterrows():
        bid = b["block_id"]
        ref = _reference_kwh(sensors, float(b["p_dc_kwp"]), gamma_p_per_c, contract)
        keep = valid & ~(shaded[bid].to_numpy() > 0)
        full, rows_only, design = e_full[bid].to_numpy(), e_rows[bid].to_numpy(), e_design[bid].to_numpy()
        s_ref, s_ref_v = ref[valid].sum(), ref[keep].sum()
        pr_raw = full[valid].sum() / s_ref * 100.0
        pr_exp = design[valid].sum() / s_ref * 100.0
        pr_ver = full[keep].sum() / s_ref_v * 100.0
        pr_exp_ver = design[keep].sum() / s_ref_v * 100.0
        model_forest_kwh = float((design * (1.0 - model_ratio[bid].to_numpy()))[valid].sum())
        forest_kwh, row_kwh = rows_only - full, design - rows_only
        forest_true, forest_true_v = forest_kwh[valid].sum() / s_ref * 100.0, forest_kwh[keep].sum() / s_ref_v * 100.0
        row_true, row_true_v = row_kwh[valid].sum() / s_ref * 100.0, row_kwh[keep].sum() / s_ref_v * 100.0
        forest_model = model_forest_kwh / s_ref * 100.0
        thr_raw, thr_ver = pr_exp * (1.0 - tol), pr_exp_ver * (1.0 - tol)
        rows.append(
            {
                "block_id": bid,
                "p_dc_kwp": float(b["p_dc_kwp"]),
                "valid_intervals": int(valid.sum()),
                "excluded_intervals": int((valid & ~keep).sum()),
                "pr_expected_pct": pr_exp,
                "pr_raw_pct": pr_raw,
                "raw_vs_expected_pp": pr_raw - pr_exp,
                "pr_expected_after_exclusion_pct": pr_exp_ver,
                "pr_verified_pct": pr_ver,
                "verified_vs_expected_pp": pr_ver - pr_exp_ver,
                "pac_threshold_pct": thr_ver,
                "pac_pass": bool(pr_ver >= thr_ver),
                "pac_threshold_raw_pct": thr_raw,
                "pr_raw_canopy_corrected_pct": pr_raw + forest_true,
                "pr_raw_canopy_corrected_model_pct": pr_raw + forest_model,
                "pac_pass_canopy_corrected": bool(pr_raw + forest_true >= thr_raw),
                "margin_after_excl_pp": pr_ver - thr_ver,
                "margin_after_excl_rel_pct": (pr_ver / thr_ver - 1.0) * 100.0,
                "within_uncertainty_band": bool(abs(pr_ver / thr_ver - 1.0) < band),
                "forest_loss_model_pp": forest_model,
                "forest_loss_true_pp": forest_true,
                "row_loss_model_pp": pr_exp * float(row_est.at[bid, "model_row_loss_pct"]) / 100.0,
                "row_loss_true_pp": row_true,
                "forest_loss_true_after_excl_pp": forest_true_v,
                "row_loss_true_after_excl_pp": row_true_v,
                "gap_closed_by_exclusion_pp": (pr_ver - pr_exp_ver) - (pr_raw - pr_exp),
                "gap_closed_canopy_pp": forest_true - forest_true_v,
                "gap_closed_rows_pp": row_true - row_true_v,
                "slope_aware_gain_model_pp": pr_raw * float(row_est.at[bid, "model_slope_aware_gain_pct"]) / 100.0,
                "fitted_cross_slope_pct": float(row_est.at[bid, "fitted_cross_slope_pct"]),
            }
        )
        sums["ref"] += s_ref
        sums["full"] += full[valid].sum()
        sums["design"] += design[valid].sum()
        sums["ref_v"] += s_ref_v
        sums["full_v"] += full[keep].sum()
        sums["design_v"] += design[keep].sum()
        sums["rows"] += row_kwh[valid].sum()
        sums["model_forest"] += model_forest_kwh
        sums["forest"] += forest_kwh[valid].sum()
        sums["forest_v"] += forest_kwh[keep].sum()
        sums["rows_v"] += row_kwh[keep].sum()

    df = pd.DataFrame(rows)
    pr_raw = sums["full"] / sums["ref"] * 100.0
    pr_exp = sums["design"] / sums["ref"] * 100.0
    pr_ver = sums["full_v"] / sums["ref_v"] * 100.0
    pr_exp_ver = sums["design_v"] / sums["ref_v"] * 100.0
    w = df["p_dc_kwp"] / df["p_dc_kwp"].sum()
    thr_raw, thr_ver = pr_exp * (1.0 - tol), pr_exp_ver * (1.0 - tol)
    forest_true, forest_true_v = sums["forest"] / sums["ref"] * 100.0, sums["forest_v"] / sums["ref_v"] * 100.0
    row_true, row_true_v = sums["rows"] / sums["ref"] * 100.0, sums["rows_v"] / sums["ref_v"] * 100.0
    forest_model = sums["model_forest"] / sums["ref"] * 100.0
    row_model = float((df["row_loss_model_pp"] * w).sum())
    plant_close = abs(pr_ver / thr_ver - 1.0) < band
    plant = {
        "p_dc_kwp": float(df["p_dc_kwp"].sum()),
        "pr_expected_pct": pr_exp,
        "pr_raw_pct": pr_raw,
        "raw_vs_expected_pp": pr_raw - pr_exp,
        "pr_expected_after_exclusion_pct": pr_exp_ver,
        "pr_verified_pct": pr_ver,
        "verified_vs_expected_pp": pr_ver - pr_exp_ver,
        "pac_threshold_pct": thr_ver,
        "pac_threshold_raw_pct": thr_raw,
        "pac_pass_raw": bool(pr_raw >= thr_raw),
        "pac_pass": bool(pr_ver >= thr_ver),
        "pr_raw_canopy_corrected_pct": pr_raw + forest_true,
        "pr_raw_canopy_corrected_model_pct": pr_raw + forest_model,
        "pac_pass_canopy_corrected": bool(pr_raw + forest_true >= thr_raw),
        "pac_pass_canopy_corrected_model": bool(pr_raw + forest_model >= thr_raw),
        "margin_after_excl_pp": pr_ver - thr_ver,
        "margin_after_excl_rel_pct": (pr_ver / thr_ver - 1.0) * 100.0,
        "excluded_share_pct": float((df["excluded_intervals"] * w).sum() / df["valid_intervals"].iloc[0] * 100.0),
        "forest_loss_model_pp": forest_model,
        "forest_loss_true_pp": forest_true,
        "row_loss_model_pp": row_model,
        "row_loss_true_pp": row_true,
        "model_loss_sum_pp": forest_model + row_model,
        "forest_loss_true_after_excl_pp": forest_true_v,
        "row_loss_true_after_excl_pp": row_true_v,
        "gap_closed_by_exclusion_pp": (pr_ver - pr_exp_ver) - (pr_raw - pr_exp),
        "gap_closed_canopy_pp": forest_true - forest_true_v,
        "gap_closed_rows_pp": row_true - row_true_v,
        "blocks_failing_after_excl": [str(b) for b in df.loc[~df["pac_pass"], "block_id"]],
        "verdicts_within_band": int(df["within_uncertainty_band"].sum()) + int(plant_close),
        "verdicts_total": int(len(df)) + 1,
        "tolerance_rel": tol,
        "uncertainty_band_rel": band,
    }
    waterfall = [
        {"step": "Raw measured PR", "value_pct": pr_raw, "delta_pp": None},
        {"step": "Raw PR + true canopy loss (no exclusion)", "value_pct": plant["pr_raw_canopy_corrected_pct"], "delta_pp": forest_true},
        {"step": "PAC threshold on all intervals", "value_pct": thr_raw, "delta_pp": None},
        {"step": "Exclude canopy-shaded intervals", "value_pct": pr_ver, "delta_pp": pr_ver - pr_raw},
        {"step": "Expected PR (design model, same intervals)", "value_pct": pr_exp_ver, "delta_pp": None},
        {"step": "PAC threshold (expected x (1 - tolerance))", "value_pct": plant["pac_threshold_pct"], "delta_pp": None},
    ]
    return {"blocks": df, "plant": plant, "waterfall": waterfall}
