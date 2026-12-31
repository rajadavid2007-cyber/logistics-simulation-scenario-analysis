"""
01_calibrate_inputs.py
Empirically calibrates stochastic demand, forecast-residual, lead-time
(Log-Normal fit for dry vs. heavy-rain monsoon regimes), and fuel-price
distributions directly from Week 3's 3-year dataset (17,536 rows, 2023-2025)
and H2 2025 held-out forecast file (2,944 rows), merged with Week 4's
network cost/emission parameters.
"""
import hashlib
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

cln_path  = "data/w3_logistics_demand_clean.csv"
pred_path = "data/w3_test_predictions_h1.csv"
w4_cfg    = json.load(open("data/w4_network_config.json", encoding="utf-8"))
w4_opt    = json.load(open("data/w4_optimization_results.json", encoding="utf-8"))

cln = pd.read_csv(cln_path, parse_dates=["date"])
pred = pd.read_csv(pred_path, parse_dates=["date"])
cln["festival_event"] = cln["festival_event"].fillna("None")
pred["festival_event"] = pred["festival_event"].fillna("None")
cln["heavy_rain"] = cln["rainfall_mm"] > 15.0

# 1. Fit Log-Normal parameters (loc=0) for lead_time_days by hub x weather regime
lt_rows = []
lt_params = {}
for hub in sorted(cln["hub"].unique()):
    lt_params[hub] = {}
    for rain_flag, regime in [(False, "dry"), (True, "heavy_rain")]:
        vals = cln[(cln["hub"] == hub) & (cln["heavy_rain"] == rain_flag)]["lead_time_days"].values
        vals = vals[vals > 0]
        # MLE log-normal (loc=0)
        log_v = np.log(vals)
        mu, sigma = float(np.mean(log_v)), float(np.std(log_v, ddof=1))
        ks_stat, ks_p = stats.kstest(vals, "lognorm", args=(sigma, 0.0, np.exp(mu)))
        lt_params[hub][regime] = {
            "n": int(len(vals)),
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals, ddof=1)), 3),
            "p90": round(float(np.percentile(vals, 90)), 3),
            "p95": round(float(np.percentile(vals, 95)), 3),
            "mu_log": round(mu, 4),
            "sigma_log": round(sigma, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p": round(float(ks_p), 4),
        }
        lt_rows.append({
            "hub": hub, "regime": regime, **lt_params[hub][regime]
        })

pd.DataFrame(lt_rows).to_csv("tables/lead_time_empirical.csv", index=False)

# 2. Forecast residual & demand stats across the 16 Hub x Category lanes (H2 2025)
cal_rows = []
lane_stats = {}
for (hub, cat), g in pred.groupby(["hub", "category"]):
    lid = f"{hub}__{cat}"
    res = (g["demand_units"] - g["pred_hgb"]).values  # actual - forecast (+ = underforecast)
    dem = g["demand_units"].values
    norm_res = g[g["festival_event"] == "None"]
    fest_res = g[g["festival_event"] == "Diwali_Window"]
    res_std = float(np.std(res, ddof=1))
    norm_std = float(np.std(norm_res["demand_units"] - norm_res["pred_hgb"], ddof=1))
    fest_std = float(np.std(fest_res["demand_units"] - fest_res["pred_hgb"], ddof=1))
    mape = float(np.mean(np.abs(res) / np.maximum(dem, 1.0)) * 100.0)
    lane_stats[lid] = {
        "hub": hub, "category": cat,
        "daily_mean_actual": round(float(np.mean(dem)), 2),
        "daily_std_actual": round(float(np.std(dem, ddof=1)), 2),
        "daily_mean_hgb": round(float(g["pred_hgb"].mean()), 2),
        "daily_mean_qopt": round(float(g["pred_qopt"].mean()), 2),
        "hgb_bias_units": round(float(np.mean(res)), 2),
        "hgb_resid_std": round(res_std, 2),
        "hgb_resid_std_normal": round(norm_std, 2),
        "hgb_resid_std_diwali": round(fest_std, 2),
        "hgb_mape_pct": round(mape, 2),
        "unit_price_inr": float(cln[cln["category"] == cat]["unit_price_inr"].iloc[0]),
        "cu_inr": float(w4_cfg["products"][cat]["cu_inr"]),
        "co_inr": float(w4_cfg["products"][cat]["co_inr"]),
        "wt_kg": float(w4_cfg["products"][cat]["wt_kg"]),
        "sla_days": float(w4_cfg["products"][cat]["sla_days"]),
    }
    cal_rows.append(lane_stats[lid])

pd.DataFrame(cal_rows).to_csv("tables/input_calibration_summary.csv", index=False)

# 3. Empirical rainfall probability by hub in H2 2025 (used for dynamic weather sampling)
rain_prob_h2 = {}
for hub, g in pred.groupby("hub"):
    daily_rain = g.groupby("date")["rainfall_mm"].first()
    rain_prob_h2[hub] = {
        "p_heavy_rain_overall": round(float((daily_rain > 15.0).mean()), 4),
        "p_heavy_rain_jul_sep": round(float((daily_rain[daily_rain.index.month <= 9] > 15.0).mean()), 4),
        "p_heavy_rain_oct_dec": round(float((daily_rain[daily_rain.index.month >= 10] > 15.0).mean()), 4),
        "mean_rain_mm_wet": round(float(daily_rain[daily_rain > 15.0].mean()) if (daily_rain > 15.0).any() else 25.0, 1),
    }

# 4. Daily correlation matrix on clean dataset
corr_mat = cln[["rainfall_mm", "port_congestion_idx", "lead_time_days", "fuel_price_inr"]].corr().round(4)
corr_mat.to_csv("tables/empirical_correlations.csv")

# 5. Inventory cost parameters derived cleanly from W3 & W4 benchmarks
# Fixed ordering/dispatch cost per replenishment order (INR) & daily holding cost (% of W3 co or annual 24%)
sim_cfg = {
    "meta": {
        "title": "Week 5 Logistics Simulation & Scenario Analysis",
        "horizon_days": 184,
        "date_start": str(pred["date"].min().date()),
        "date_end": str(pred["date"].max().date()),
        "w3_clean_sha256": hashlib.sha256(open(cln_path, "rb").read()).hexdigest()[:16],
        "w3_pred_sha256": hashlib.sha256(open(pred_path, "rb").read()).hexdigest()[:16],
        "w4_s1_cost_lakh": w4_opt["scenarios"]["S1_CostOptimal_MILP"]["total_cost_lakh"],
        "w4_s4_cost_lakh": w4_opt["s4_pt5_knee"]["total_cost_lakh"],
        "w4_s4_co2_t": w4_opt["s4_pt5_knee"]["co2_tonnes"],
        "w4_s1_co2_t": w4_opt["scenarios"]["S1_CostOptimal_MILP"]["co2_tonnes"],
        "fuel_mean_inr_l": round(float(cln["fuel_price_inr"].mean()), 2),
        "fuel_std_inr_l": round(float(cln["fuel_price_inr"].std(ddof=1)), 2),
    },
    "order_fixed_inr": {
        "FMCG_Express": 6500.0,
        "Apparel_Retail": 8500.0,
        "Electronics": 14000.0,
        "Pharma_ColdChain": 12000.0,
    },
    # Daily holding cost per unit = W3 co_inr / 30 (reflects capital + warehouse + cold-chain spoilage)
    "daily_holding_divisor": 30.0,
    # Transport cost per unit primary + last-mile (calibrated to W4 S4-Pt5 logistics averages)
    "base_freight_per_u": {
        "FMCG_Express": 14.5,
        "Apparel_Retail": 8.2,
        "Electronics": 28.0,
        "Pharma_ColdChain": 22.0,
    },
    "co2_kg_per_u": {
        "FMCG_Express": 0.165,
        "Apparel_Retail": 0.068,
        "Electronics": 0.185,
        "Pharma_ColdChain": 0.140,
    },
    "lt_params": lt_params,
    "lane_stats": lane_stats,
    "rain_prob_h2": rain_prob_h2,
    "w4_modes": w4_cfg["modes"],
    "w4_dcs": w4_cfg["dcs"],
}

with open("data/simulation_config.json", "w", encoding="utf-8") as f:
    json.dump(sim_cfg, f, indent=2)

print("01_calibrate_inputs.py complete!")
print("W3 pred SHA256:", sim_cfg["meta"]["w3_pred_sha256"])
print("Rain->LeadTime r:", corr_mat.loc["rainfall_mm", "lead_time_days"],
      "| PortCongestion->LeadTime r:", corr_mat.loc["port_congestion_idx", "lead_time_days"])
print("Mumbai dry vs heavy rain mean (d):",
      lt_params["Mumbai_West"]["dry"]["mean"], "->", lt_params["Mumbai_West"]["heavy_rain"]["mean"])
print("Chennai dry vs heavy rain mean (d):",
      lt_params["Chennai_South"]["dry"]["mean"], "->", lt_params["Chennai_South"]["heavy_rain"]["mean"])
print("Mean HGB MAPE across 16 lanes:", round(pd.DataFrame(cal_rows)["hgb_mape_pct"].mean(), 2), "%")
