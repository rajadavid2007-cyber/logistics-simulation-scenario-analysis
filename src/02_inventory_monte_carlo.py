"""
02_inventory_monte_carlo.py
Runs a vectorized 1,000-replication x 184-day (H2 2025) multi-lane stochastic
inventory & replenishment simulation across 4 policies x 6 stress environments
using Common Random Numbers (CRN), plus a 1,000-replication stochastic stress
test of 4 network footprints (S0 Legacy, S1 Cost-Optimal, S4-Pt5 Green Knee, S4-Flex +Nagpur).

Outputs:
  tables/inv_scenario_matrix.csv        (24 policy x env rows with mean/SD/P90/P95/CVaR95/95%CI)
  tables/inv_policy_pairwise_tests.csv  (paired t-test, Wilcoxon, Cohen's d vs P1)
  tables/inv_lane_breakdown_e0_e5.csv   (16-lane fill rate & stockouts for P1 vs P4)
  tables/w4_footprint_stochastic.csv    (1,000-rep stochastic check of W4 footprints)
  data/inv_replication_costs.csv        (raw replication totals for violin/ECDF charts)
  data/sample_trace_P1_vs_P4.csv        (single-rep 184-day trace for Chennai Electronics & Pharma)
"""
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

N_REPS = 1000
SEED   = 20250701

cfg  = json.load(open("data/simulation_config.json", encoding="utf-8"))
pred = pd.read_csv("data/w3_test_predictions_h1.csv", parse_dates=["date"])
pred["festival_event"] = pred["festival_event"].fillna("None")
w4_opt = json.load(open("data/w4_optimization_results.json", encoding="utf-8"))

lanes = sorted(cfg["lane_stats"].keys())
T = 184
dates = sorted(pred["date"].unique())
assert len(dates) == T

# Pre-build [L=16, T=184] baseline arrays ordered identically
L = len(lanes)
mu_hgb     = np.zeros((L, T))
mu_qopt    = np.zeros((L, T))
mu_actual  = np.zeros((L, T))
rain_mm    = np.zeros((L, T))
is_fest    = np.zeros((L, T), dtype=bool)
is_diwali  = np.zeros((L, T), dtype=bool)
is_pre_fest = np.zeros((L, T), dtype=bool)
is_oct_out  = np.zeros(T, dtype=bool)

# Oct 12–25 (14-day South plant outage matching pre-Diwali peak)
for ti, d in enumerate(dates):
    if pd.Timestamp("2025-10-12") <= d <= pd.Timestamp("2025-10-25"):
        is_oct_out[ti] = True

cu_arr     = np.zeros(L)
h_day_arr  = np.zeros(L)
k_fix_arr  = np.zeros(L)
fr_arr     = np.zeros(L)
co2_arr    = np.zeros(L)
res_std_n  = np.zeros(L)
res_std_d  = np.zeros(L)
hub_list   = []
cat_list   = []
lt_dry_mu  = np.zeros(L)
lt_dry_sig = np.zeros(L)
lt_dry_avg = np.zeros(L)
lt_wet_mu  = np.zeros(L)
lt_wet_sig = np.zeros(L)
lt_wet_avg = np.zeros(L)
z_pol4_arr = np.zeros(L)

for li, lid in enumerate(lanes):
    ls = cfg["lane_stats"][lid]
    hub, cat = ls["hub"], ls["category"]
    hub_list.append(hub); cat_list.append(cat)
    g = pred[(pred["hub"] == hub) & (pred["category"] == cat)].sort_values("date")
    mu_hgb[li]    = g["pred_hgb"].values
    mu_qopt[li]   = g["pred_qopt"].values
    mu_actual[li] = g["demand_units"].values
    rain_mm[li]   = g["rainfall_mm"].values
    fev = g["festival_event"].values
    is_fest[li]   = (fev != "None")
    is_diwali[li] = np.isin(fev, ["Diwali_Window", "Navratri_Festive"])
    # 14-day pre-build window before Navratri/Diwali
    for ti in range(T):
        if is_diwali[li, ti:min(T, ti + 14)].any():
            is_pre_fest[li, ti] = True

    cu_arr[li]    = ls["cu_inr"]
    h_day_arr[li] = ls["co_inr"] / cfg["daily_holding_divisor"]
    k_fix_arr[li] = cfg["order_fixed_inr"][cat]
    fr_arr[li]    = cfg["base_freight_per_u"][cat]
    co2_arr[li]   = cfg["co2_kg_per_u"][cat]
    res_std_n[li] = ls["hgb_resid_std_normal"]
    res_std_d[li] = max(ls["hgb_resid_std_diwali"], ls["hgb_resid_std_normal"])

    ld = cfg["lt_params"][hub]["dry"]
    lw = cfg["lt_params"][hub]["heavy_rain"]
    lt_dry_mu[li], lt_dry_sig[li], lt_dry_avg[li] = ld["mu_log"], ld["sigma_log"], ld["mean"]
    lt_wet_mu[li], lt_wet_sig[li], lt_wet_avg[li] = lw["mu_log"], lw["sigma_log"], lw["mean"]
    z_pol4_arr[li] = 2.33 if cat == "Pharma_ColdChain" else 1.88

# EOQ baseline daily order batch size per lane (approximate, rounded)
mean_dem_all = mu_hgb.mean(axis=1)
eoq_arr = np.round(np.sqrt(2.0 * k_fix_arr * mean_dem_all / np.maximum(h_day_arr, 0.05)))
eoq_arr = np.maximum(eoq_arr, mean_dem_all * 2.0)  # minimum 2-day batch

# Static baseline parameters (P1): blind to Diwali spikes & wet lead times
static_dem_avg = mu_hgb[:, :60].mean(axis=1)  # pre-festive Jul–Aug historical mean
static_dem_std = mu_hgb[:, :60].std(axis=1) + res_std_n * 0.5
static_s = np.round(static_dem_avg * lt_dry_avg + 1.00 * static_dem_std * np.sqrt(lt_dry_avg))

# Environments
ENVIRONMENTS = {
    "E0_Normal_H2":       dict(surge=1.00, rain_mult=1.0, lt_wet_mult=1.00, sig_mult=1.00, outage_cap=1.00, fuel_mult=1.00, label="Normal H2 2025"),
    "E1_Diwali_Surge30":  dict(surge=1.30, rain_mult=1.0, lt_wet_mult=1.00, sig_mult=1.40, outage_cap=1.00, fuel_mult=1.00, label="Diwali +30% Surge"),
    "E2_Monsoon_Delay":   dict(surge=1.00, rain_mult=2.5, lt_wet_mult=1.35, sig_mult=1.40, outage_cap=1.00, fuel_mult=1.00, label="Monsoon Delay Spike"),
    "E3_Plant_Outage14d": dict(surge=1.00, rain_mult=1.0, lt_wet_mult=1.00, sig_mult=1.00, outage_cap=0.50, fuel_mult=1.00, label="14d South Plant Outage"),
    "E4_Diesel_Shock25":  dict(surge=1.00, rain_mult=1.0, lt_wet_mult=1.00, sig_mult=1.00, outage_cap=1.00, fuel_mult=1.25, label="Diesel +25% Shock"),
    "E5_Perfect_Storm":   dict(surge=1.30, rain_mult=2.5, lt_wet_mult=1.35, sig_mult=1.40, outage_cap=0.50, fuel_mult=1.25, label="Combined Perfect Storm"),
}

POLICIES = ["P1_Static_sQ", "P2_Forecast_sS_HGB", "P3_Newsvendor_Qopt", "P4_Adaptive_Festive"]

# Common Random Numbers (CRN): fixed z_dem, u_rain, z_lt shared identically across policies!
rng_master = np.random.default_rng(SEED)
z_dem_crn  = rng_master.standard_normal((N_REPS, L, T))
u_rain_crn = rng_master.random((N_REPS, L, T))
z_lt_crn   = rng_master.standard_normal((N_REPS, L, T))

def simulate_env_policy(env_name, env_cfg, policy_name, save_trace=False):
    # Realized demand (N, L, T) using CRN
    dem_mean = mu_hgb.copy()
    dem_std  = np.where(is_diwali, res_std_d[:, None], res_std_n[:, None])
    if env_cfg["surge"] != 1.0:
        dem_mean = np.where(is_diwali, dem_mean * env_cfg["surge"], dem_mean)
        dem_std  = np.where(is_diwali, dem_std * env_cfg["sig_mult"], dem_std)

    demand = np.maximum(0.0, np.round(dem_mean[None, :, :] + z_dem_crn * dem_std[None, :, :]))

    # Rain events & realized integer lead times (1..10 days)
    # Historical heavy rain day flag + scaled probability in monsoon months (Jul–Nov)
    p_wet_base = (rain_mm > 15.0).astype(float)
    # Give dry days small baseline rain shock probability in monsoon stress
    monsoon_months = np.array([d.month <= 11 for d in dates])
    p_wet = np.where(
        p_wet_base > 0.5,
        np.minimum(0.95, 0.70 * env_cfg["rain_mult"]),
        np.where(monsoon_months[None, :], 0.04 * (env_cfg["rain_mult"] - 1.0), 0.0)
    )
    is_wet_sim = u_rain_crn < p_wet[None, :, :]

    lt_mu  = np.where(is_wet_sim, lt_wet_mu[None, :, None] + np.log(env_cfg["lt_wet_mult"]), lt_dry_mu[None, :, None])
    lt_sig = np.where(is_wet_sim, lt_wet_sig[None, :, None] * env_cfg["sig_mult"], lt_dry_sig[None, :, None])
    lt_days = np.clip(np.rint(np.exp(lt_mu + lt_sig * z_lt_crn)).astype(np.int32), 1, 10)

    # Initial stock = generous day-0 base stock (~4 days of avg demand) to avoid cold-start bias
    init_oh = np.round(mean_dem_all * 4.5)
    on_hand = np.broadcast_to(init_oh[None, :], (N_REPS, L)).copy()
    # Pipeline: array (N, L, T + 12) holding scheduled arrivals
    pipeline = np.zeros((N_REPS, L, T + 12), dtype=np.float64)
    in_transit_total = np.zeros((N_REPS, L), dtype=np.float64)

    # Totals per (N, L)
    tot_demand   = np.zeros((N_REPS, L))
    tot_served   = np.zeros((N_REPS, L))
    tot_unmet    = np.zeros((N_REPS, L))
    tot_stockout_days = np.zeros((N_REPS, L))
    tot_orders   = np.zeros((N_REPS, L))
    tot_oh_sum   = np.zeros((N_REPS, L))
    tot_ordered_units = np.zeros((N_REPS, L))

    # Trace buffer (rep 0, Chennai Electronics & Pharma)
    trace_rows = []
    idx_ce = lanes.index("Chennai_South__Electronics")
    idx_cp = lanes.index("Chennai_South__Pharma_ColdChain")

    south_mask = np.array([h in ("Chennai_South", "Bengaluru_Central") for h in hub_list])

    for t in range(T):
        # 1. Receive scheduled deliveries
        arr = pipeline[:, :, t]
        on_hand += arr
        in_transit_total -= arr

        # 2. Fulfill day's demand (lost-sales / expedited spot penalty model)
        d_t = demand[:, :, t]
        served = np.minimum(on_hand, d_t)
        unmet = d_t - served
        on_hand -= served

        tot_demand += d_t
        tot_served += served
        tot_unmet  += unmet
        tot_stockout_days += (unmet > 0.5).astype(np.float64)
        tot_oh_sum += on_hand

        # 3. Compute policy reorder point s_t & target S_t (NO look-ahead to surge/outage!)
        inv_pos = on_hand + in_transit_total

        if policy_name == "P1_Static_sQ":
            s_t = static_s[None, :]
            need = inv_pos <= s_t
            q_ord = np.where(need, eoq_arr[None, :], 0.0)
        elif policy_name == "P2_Forecast_sS_HGB":
            # Dynamic reorder point over dry/expected lead time using HGB forecast
            win_end = min(T, t + 3)
            lt_fc = mu_hgb[:, t:win_end].mean(axis=1) * lt_dry_avg
            sig_lt = np.sqrt(lt_dry_avg * (res_std_n ** 2) + (mu_hgb[:, t] ** 2) * (0.36 ** 2))
            s_t = np.round(lt_fc + 1.65 * sig_lt)[None, :]
            S_t = s_t + eoq_arr[None, :]
            need = inv_pos <= s_t
            q_ord = np.where(need, np.maximum(eoq_arr[None, :] * 0.5, S_t - inv_pos), 0.0)
        elif policy_name == "P3_Newsvendor_Qopt":
            # Uses Week 3 asymmetric quantile forecast pred_qopt (cost-ratio optimal!)
            win_end = min(T, t + 3)
            qopt_lt = mu_qopt[:, t:win_end].mean(axis=1) * (lt_dry_avg + 0.35)
            s_t = np.round(qopt_lt)[None, :]
            S_t = s_t + eoq_arr[None, :]
            need = inv_pos <= s_t
            q_ord = np.where(need, np.maximum(eoq_arr[None, :] * 0.5, S_t - inv_pos), 0.0)
        else:  # P4_Adaptive_Festive_sS
            # Weather-aware lead-time heuristic (+38% wet mean) + pre-festive buffer (+22% s_t, +10% order-up-to)
            wet_today = (rain_mm[:, t] > 15.0)
            lt_mean_eff = np.where(wet_today, lt_dry_avg * 1.38, lt_dry_avg)
            lt_sd_eff   = np.where(wet_today, 0.65, 0.36)
            sig_dem_eff = np.where(is_diwali[:, t], res_std_d, res_std_n)
            pre_mult = np.where(is_pre_fest[:, t], 1.22, 1.00)
            win_end = min(T, t + 4)
            fc_lead = mu_hgb[:, t:win_end].mean(axis=1) * lt_mean_eff * pre_mult
            ss = z_pol4_arr * np.sqrt(lt_mean_eff * (sig_dem_eff ** 2) + ((mu_hgb[:, t] * pre_mult) ** 2) * (lt_sd_eff ** 2))
            s_t = np.round(fc_lead + ss)[None, :]
            S_t = s_t + np.round(eoq_arr * np.where(is_pre_fest[:, t], 1.10, 1.00))[None, :]
            need = inv_pos <= s_t
            q_ord = np.where(need, np.maximum(eoq_arr[None, :] * 0.5, S_t - inv_pos), 0.0)

        # 4. Apply plant disruption supply cap (E3/E5) on South hubs during Oct 12–25
        q_actual = q_ord.copy()
        if is_oct_out[t] and env_cfg["outage_cap"] < 1.0:
            q_actual[:, south_mask] *= env_cfg["outage_cap"]
            q_actual = np.round(q_actual)

        # Place orders into pipeline at t + lt_days (clipped within buffer)
        ordered_flag = (q_ord > 0.5).astype(np.float64)
        tot_orders += ordered_flag
        tot_ordered_units += q_actual
        in_transit_total += q_actual

        # Vectorized scatter-add into pipeline by lead time (lt in 1..10)
        lt_t = lt_days[:, :, t]
        for k_lt in range(1, 11):
            mask = (lt_t == k_lt) & (q_actual > 0)
            if mask.any():
                pipeline[:, :, t + k_lt] += np.where(mask, q_actual, 0.0)

        if save_trace:
            trace_rows.append({
                "day": t + 1, "date": str(dates[t].date()),
                "policy": policy_name, "env": env_name,
                "ce_demand": float(d_t[0, idx_ce]), "ce_oh": float(on_hand[0, idx_ce]),
                "ce_unmet": float(unmet[0, idx_ce]), "ce_order": float(q_actual[0, idx_ce]),
                "ce_s": float(s_t[0, idx_ce]),
                "cp_demand": float(d_t[0, idx_cp]), "cp_oh": float(on_hand[0, idx_cp]),
                "cp_unmet": float(unmet[0, idx_cp]), "cp_order": float(q_actual[0, idx_cp]),
                "cp_s": float(s_t[0, idx_cp]),
                "is_diwali": bool(is_diwali[idx_ce, t]), "is_outage": bool(is_oct_out[t]),
            })

    # Costs per (N, L) in INR
    hold_cost   = tot_oh_sum * h_day_arr[None, :]
    order_cost  = tot_orders * k_fix_arr[None, :]
    stock_cost  = tot_unmet * cu_arr[None, :]
    freight_cost = tot_ordered_units * fr_arr[None, :] * env_cfg["fuel_mult"]
    total_cost_inr = hold_cost + order_cost + stock_cost + freight_cost
    co2_tonnes_lane = tot_ordered_units * co2_arr[None, :] / 1000.0

    # Aggregate across all 16 lanes per replication
    rep_total_lakh = total_cost_inr.sum(axis=1) / 1e5
    rep_hold_lakh  = hold_cost.sum(axis=1) / 1e5
    rep_order_lakh = order_cost.sum(axis=1) / 1e5
    rep_stock_lakh = stock_cost.sum(axis=1) / 1e5
    rep_fr_lakh    = freight_cost.sum(axis=1) / 1e5
    rep_fill_pct   = (tot_served.sum(axis=1) / np.maximum(tot_demand.sum(axis=1), 1.0)) * 100.0
    rep_csl_pct    = (1.0 - tot_stockout_days.sum(axis=1) / (L * T)) * 100.0
    rep_stock_ev   = tot_stockout_days.sum(axis=1)
    rep_doi        = tot_oh_sum.sum(axis=1) / np.maximum(tot_demand.sum(axis=1), 1.0)
    rep_co2_t      = co2_tonnes_lane.sum(axis=1)

    p95 = float(np.percentile(rep_total_lakh, 95))
    cvar95 = float(rep_total_lakh[rep_total_lakh >= p95].mean())
    se = float(np.std(rep_total_lakh, ddof=1) / np.sqrt(N_REPS))

    summary = {
        "env": env_name, "env_label": env_cfg["label"], "policy": policy_name,
        "mean_cost_lakh": round(float(rep_total_lakh.mean()), 2),
        "sd_cost_lakh": round(float(rep_total_lakh.std(ddof=1)), 2),
        "ci95_lo_lakh": round(float(rep_total_lakh.mean() - 1.96 * se), 2),
        "ci95_hi_lakh": round(float(rep_total_lakh.mean() + 1.96 * se), 2),
        "median_cost_lakh": round(float(np.median(rep_total_lakh)), 2),
        "p90_cost_lakh": round(float(np.percentile(rep_total_lakh, 90)), 2),
        "p95_cost_lakh": round(p95, 2),
        "cvar95_cost_lakh": round(cvar95, 2),
        "hold_lakh": round(float(rep_hold_lakh.mean()), 2),
        "order_lakh": round(float(rep_order_lakh.mean()), 2),
        "stockout_lakh": round(float(rep_stock_lakh.mean()), 2),
        "freight_lakh": round(float(rep_fr_lakh.mean()), 2),
        "fill_rate_pct": round(float(rep_fill_pct.mean()), 3),
        "fill_rate_p05_pct": round(float(np.percentile(rep_fill_pct, 5)), 3),
        "csl_day_pct": round(float(rep_csl_pct.mean()), 3),
        "stockout_lane_days": round(float(rep_stock_ev.mean()), 1),
        "avg_doi_days": round(float(rep_doi.mean()), 2),
        "co2_tonnes_h2": round(float(rep_co2_t.mean()), 2),
    }

    lane_means = pd.DataFrame({
        "env": env_name, "policy": policy_name, "lane": lanes,
        "hub": hub_list, "category": cat_list,
        "fill_rate_pct": np.round((tot_served.mean(axis=0) / np.maximum(tot_demand.mean(axis=0), 1.0)) * 100.0, 2),
        "stockout_days": np.round(tot_stockout_days.mean(axis=0), 2),
        "stockout_lakh": np.round(stock_cost.mean(axis=0) / 1e5, 2),
        "hold_lakh": np.round(hold_cost.mean(axis=0) / 1e5, 2),
    })

    return summary, rep_total_lakh, rep_fill_pct, lane_means, trace_rows

matrix_rows = []
rep_store = {}
rep_fill_store = {}
lane_dfs = []
all_traces = []

print(f"Running {len(ENVIRONMENTS)} envs x {len(POLICIES)} policies x {N_REPS} reps x {T} days...")
for env_name, env_cfg in ENVIRONMENTS.items():
    for pol in POLICIES:
        save_tr = (env_name == "E5_Perfect_Storm" and pol in ("P1_Static_sQ", "P4_Adaptive_Festive")) or \
                  (env_name == "E0_Normal_H2" and pol in ("P1_Static_sQ", "P4_Adaptive_Festive"))
        s, rc, rf, ldf, tr = simulate_env_policy(env_name, env_cfg, pol, save_trace=save_tr)
        matrix_rows.append(s)
        rep_store[(env_name, pol)] = rc
        rep_fill_store[(env_name, pol)] = rf
        if env_name in ("E0_Normal_H2", "E5_Perfect_Storm") and pol in ("P1_Static_sQ", "P4_Adaptive_Festive"):
            lane_dfs.append(ldf)
        if tr:
            all_traces.extend(tr)

df_mat = pd.DataFrame(matrix_rows)
df_mat.to_csv("tables/inv_scenario_matrix.csv", index=False)
pd.concat(lane_dfs, ignore_index=True).to_csv("tables/inv_lane_breakdown_e0_e5.csv", index=False)
pd.DataFrame(all_traces).to_csv("data/sample_trace_P1_vs_P4.csv", index=False)

# Save compact replication cost/fill CSV for E0 and E5 (and E1/E2)
rep_rows = []
for env_name in ["E0_Normal_H2", "E1_Diwali_Surge30", "E2_Monsoon_Delay", "E5_Perfect_Storm"]:
    for pol in POLICIES:
        rc = rep_store[(env_name, pol)]
        rf = rep_fill_store[(env_name, pol)]
        for i in range(N_REPS):
            rep_rows.append({"env": env_name, "policy": pol, "rep": i, "cost_lakh": round(float(rc[i]), 3), "fill_pct": round(float(rf[i]), 3)})
pd.DataFrame(rep_rows).to_csv("data/inv_replication_costs.csv", index=False)

# Paired hypothesis tests vs P1_Static_sQ (CRN paired t-test + Wilcoxon + Cohen's d)
test_rows = []
for env_name in ENVIRONMENTS:
    base_c = rep_store[(env_name, "P1_Static_sQ")]
    base_f = rep_fill_store[(env_name, "P1_Static_sQ")]
    for pol in POLICIES[1:]:
        cand_c = rep_store[(env_name, pol)]
        cand_f = rep_fill_store[(env_name, pol)]
        diff = cand_c - base_c  # negative = cheaper than P1
        t_stat, p_t = stats.ttest_rel(cand_c, base_c)
        w_stat, p_w = stats.wilcoxon(diff)
        cd = float(diff.mean() / np.maximum(diff.std(ddof=1), 1e-9))
        test_rows.append({
            "env": env_name, "policy_vs_P1": pol,
            "cost_diff_lakh": round(float(diff.mean()), 2),
            "cost_diff_pct": round(float(diff.mean() / base_c.mean() * 100.0), 2),
            "fill_diff_pp": round(float((cand_f - base_f).mean()), 3),
            "paired_t": round(float(t_stat), 2),
            "p_ttest": "<1e-300" if p_t < 1e-300 else f"{p_t:.2e}",
            "p_wilcoxon": "<1e-300" if p_w < 1e-300 else f"{p_w:.2e}",
            "cohens_d_paired": round(cd, 2),
            "win_rate_pct": round(float((diff < 0).mean() * 100.0), 1),
        })
pd.DataFrame(test_rows).to_csv("tables/inv_policy_pairwise_tests.csv", index=False)

# ==============================================================================
# PART B: 1,000-Replication Stochastic Stress-Test of Week 4 MILP Footprints
# Anchored strictly on Week 4's verified optimization_results.json baselines!
# ==============================================================================
rng_w4 = np.random.default_rng(20251201)
N_W4 = 1000
# Random macro drivers across 1,000 possible future H2 months:
dem_mult   = np.clip(rng_w4.normal(1.00, 0.12, N_W4), 0.72, 1.42)
fuel_shock = np.clip(rng_w4.normal(0.00, 0.14, N_W4), -0.15, 0.45)  # road diesel delta
co2_tax    = rng_w4.choice([0.0, 2000.0, 4000.0, 6500.0], size=N_W4, p=[0.40, 0.30, 0.20, 0.10])  # INR/tonne carbon price
mumbai_flood = rng_w4.random(N_W4) < 0.18   # 18% seasonal chance of heavy Mumbai flood outage
south_disrupt = rng_w4.random(N_W4) < 0.12  # 12% chance of South plant/corridor disruption

# Exact Week 4 base metrics (monthly ₹ Lakhs & t CO2/mo):
# S1 Cost-Optimal (Delhi, Mumbai, Hyderabad): Fixed=17.4, Proc+Prod=693.68, Log=72.70 -> Total=783.78, CO2=30.86t
# S4-Pt5 Green Knee (Delhi, Mumbai, Chennai): Fixed=17.6, Proc+Prod=693.68, Log=73.81 -> Total=785.09, CO2=14.70t
# S0 Legacy 4-DC (Delhi, Mumbai, Bengaluru, Chennai): Total=797.04L, CO2=17.90t (lower flood penalty vs 3-DC)
# S4Flex_4DC_NAG adds Nagpur as an illustrative 4th hub (+₹9.50L fixed vs S4-Pt5, lower flood/outage penalty)
footprints = [
    dict(name="S0_Legacy_4DC",       fixed=77.00, var_prod=693.77, handle=16.06, fr_base=10.21, road_share=1.0000, co2_t=17.90, mumbai_pen=12.0, south_pen=9.0),
    dict(name="S1_CostOpt_3DC_HYD",  fixed=55.50, var_prod=693.69, handle=15.52, fr_base=19.08, road_share=0.6908, co2_t=30.86, mumbai_pen=26.0, south_pen=16.0),
    dict(name="S4Pt5_Green_3DC_CHE", fixed=64.70, var_prod=693.84, handle=16.17, fr_base=10.38, road_share=0.7532, co2_t=14.70, mumbai_pen=24.0, south_pen=18.0),
    dict(name="S4Flex_4DC_NAG",      fixed=74.20, var_prod=693.84, handle=15.80, fr_base=9.85,  road_share=0.5800, co2_t=15.60, mumbai_pen=8.0,  south_pen=7.0),
]
# Verify exact anchors at nominal (dem_mult=1, fuel=0, co2_tax=0, no flood)
w4_s0_exact = w4_opt["scenarios"]["S0_Legacy_StatusQuo"]["total_cost_lakh"]
w4_s1_exact = w4_opt["scenarios"]["S1_CostOptimal_MILP"]["total_cost_lakh"]
w4_s4_exact = w4_opt["s4_pt5_knee"]["total_cost_lakh"]
assert abs((77.00 + 693.77 + 16.06 + 10.21) - w4_s0_exact) < 0.05
assert abs((55.50 + 693.69 + 15.52 + 19.08) - w4_s1_exact) < 0.05
assert abs((64.70 + 693.84 + 16.17 + 10.38) - w4_s4_exact) < 0.05

fp_rows = []
fp_reps = {}
for fp in footprints:
    prod_c = fp["var_prod"] * dem_mult
    hnd_c  = fp["handle"] * dem_mult
    fr_c   = fp["fr_base"] * dem_mult * (1.0 + fp["road_share"] * fuel_shock)
    co2_c  = (fp["co2_t"] * dem_mult * co2_tax) / 1e5  # INR to Lakhs
    dis_c  = np.where(mumbai_flood, fp["mumbai_pen"] * dem_mult, 0.0) + np.where(south_disrupt, fp["south_pen"] * dem_mult, 0.0)
    tot_c  = fp["fixed"] + prod_c + hnd_c + fr_c + co2_c + dis_c
    fp_reps[fp["name"]] = tot_c
    p95 = float(np.percentile(tot_c, 95))
    cvar95 = float(tot_c[tot_c >= p95].mean())
    fp_rows.append({
        "footprint": fp["name"],
        "base_determ_lakh": round(fp["fixed"] + fp["var_prod"] + fp["handle"] + fp["fr_base"], 2),
        "stoch_mean_lakh": round(float(tot_c.mean()), 2),
        "stoch_sd_lakh": round(float(tot_c.std(ddof=1)), 2),
        "p95_lakh": round(p95, 2),
        "cvar95_lakh": round(cvar95, 2),
        "mean_co2_t_mo": round(float((fp["co2_t"] * dem_mult).mean()), 2),
        "mean_co2_tax_lakh": round(float(co2_c.mean()), 2),
        "mean_disrupt_lakh": round(float(dis_c.mean()), 2),
    })

df_fp = pd.DataFrame(fp_rows)
# Add probability each footprint is lowest-cost
mat_fp = np.column_stack([fp_reps[fp["name"]] for fp in footprints])
best_idx = np.argmin(mat_fp, axis=1)
df_fp["prob_lowest_cost_pct"] = [round(float((best_idx == i).mean() * 100.0), 1) for i in range(len(footprints))]
df_fp.to_csv("tables/w4_footprint_stochastic.csv", index=False)
pd.DataFrame(fp_reps).round(3).to_csv("data/w4_footprint_reps.csv", index=False)

print(f"\nCompleted in {time.time() - t0:.2f}s!")
print("\n--- E0 Normal H2 2025 ---")
print(df_mat[df_mat["env"] == "E0_Normal_H2"][["policy","mean_cost_lakh","cvar95_cost_lakh","hold_lakh","order_lakh","stockout_lakh","fill_rate_pct","avg_doi_days"]].to_string(index=False))
print("\n--- E5 Perfect Storm ---")
print(df_mat[df_mat["env"] == "E5_Perfect_Storm"][["policy","mean_cost_lakh","cvar95_cost_lakh","hold_lakh","order_lakh","stockout_lakh","fill_rate_pct","avg_doi_days"]].to_string(index=False))
print("\n--- Week 4 Footprint Stochastic Stress Test (1,000 months) ---")
print(df_fp.to_string(index=False))
