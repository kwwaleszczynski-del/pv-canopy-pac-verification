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
    - modelled losses (analysis) are reported next to the true losses injected by the synthetic plant.
    """
    valid = sensors["poa_meas_wm2"].to_numpy() >= contract.min_poa_wm2
    piv = lambda df, col: df.pivot(index="interval_start_utc", columns="block_id", values=col).reindex(sensors.index)
    e_full, e_rows, e_design = piv(sim_full, "e_ac_kwh"), piv(sim_rows_only, "e_ac_kwh"), piv(sim_design, "e_ac_kwh")
    shaded = piv(analysis, "model_shaded_strings")
    model_ratio = piv(analysis, "model_power_ratio")
    row_est = row_estimate.set_index("block_id")

    rows = []
    sums = {k: 0.0 for k in ("ref", "full", "design", "ref_v", "full_v", "design_v", "rows", "model_forest")}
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
                "pac_threshold_pct": pr_exp_ver * (1.0 - contract.tolerance_rel),
                "pac_pass": bool(pr_ver >= pr_exp_ver * (1.0 - contract.tolerance_rel)),
                "forest_loss_model_pp": model_forest_kwh / s_ref * 100.0,
                "forest_loss_true_pp": (rows_only - full)[valid].sum() / s_ref * 100.0,
                "row_loss_model_pp": pr_exp * float(row_est.at[bid, "model_row_loss_pct"]) / 100.0,
                "row_loss_true_pp": (design - rows_only)[valid].sum() / s_ref * 100.0,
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
        sums["rows"] += (design - rows_only)[valid].sum()
        sums["model_forest"] += model_forest_kwh

    df = pd.DataFrame(rows)
    pr_raw = sums["full"] / sums["ref"] * 100.0
    pr_exp = sums["design"] / sums["ref"] * 100.0
    pr_ver = sums["full_v"] / sums["ref_v"] * 100.0
    pr_exp_ver = sums["design_v"] / sums["ref_v"] * 100.0
    w = df["p_dc_kwp"] / df["p_dc_kwp"].sum()
    plant = {
        "p_dc_kwp": float(df["p_dc_kwp"].sum()),
        "pr_expected_pct": pr_exp,
        "pr_raw_pct": pr_raw,
        "raw_vs_expected_pp": pr_raw - pr_exp,
        "pr_expected_after_exclusion_pct": pr_exp_ver,
        "pr_verified_pct": pr_ver,
        "verified_vs_expected_pp": pr_ver - pr_exp_ver,
        "pac_threshold_pct": pr_exp_ver * (1.0 - contract.tolerance_rel),
        "pac_pass_raw": bool(pr_raw >= pr_exp * (1.0 - contract.tolerance_rel)),
        "pac_pass": bool(pr_ver >= pr_exp_ver * (1.0 - contract.tolerance_rel)),
        "excluded_share_pct": float((df["excluded_intervals"] * w).sum() / df["valid_intervals"].iloc[0] * 100.0),
        "forest_loss_model_pp": sums["model_forest"] / sums["ref"] * 100.0,
        "forest_loss_true_pp": float((df["forest_loss_true_pp"] * w).sum()),
        "row_loss_model_pp": float((df["row_loss_model_pp"] * w).sum()),
        "row_loss_true_pp": sums["rows"] / sums["ref"] * 100.0,
        "tolerance_rel": contract.tolerance_rel,
    }
    waterfall = [
        {"step": "Raw measured PR", "value_pct": pr_raw, "delta_pp": None},
        {"step": "Exclude canopy-shaded intervals", "value_pct": pr_ver, "delta_pp": pr_ver - pr_raw},
        {"step": "Expected PR (design model, same intervals)", "value_pct": pr_exp_ver, "delta_pp": None},
        {"step": "PAC threshold (expected x (1 - tolerance))", "value_pct": plant["pac_threshold_pct"], "delta_pp": None},
    ]
    return {"blocks": df, "plant": plant, "waterfall": waterfall}
