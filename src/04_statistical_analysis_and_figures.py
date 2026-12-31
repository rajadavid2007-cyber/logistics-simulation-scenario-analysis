"""
04_statistical_analysis_and_figures.py
Runs OAT sensitivity analysis (±20%/±25% drivers on P4 under E5 Perfect Storm),
compiles cross-module statistical summaries, and generates 10 publication-grade
colorblind-safe Okabe-Ito-aligned visualizations (figures/fig01–fig10.png, 200 DPI).
"""
import json
import math
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

NAVY   = "#1B365D"
TEAL   = "#2A9D8F"
CORAL  = "#D95F02"
AMBER  = "#E69F00"
SLATE  = "#64748B"
INDIGO = "#456990"
SOFT   = "#F4F7FA"
BORDER = "#CBD5E1"
L_CORAL = "#FFF2EA"
L_TEAL  = "#E6F4F1"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER, "axes.linewidth": 0.85,
    "axes.titlesize": 10.0, "axes.titleweight": "bold",
    "axes.labelsize": 8.4, "xtick.labelsize": 7.7, "ytick.labelsize": 7.7,
    "legend.fontsize": 7.3, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.45,
})

def add_footer(fig, text, y=0.008):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.1, color=SLATE, style="italic")

# Load all verified outputs
cfg       = json.load(open("data/simulation_config.json", encoding="utf-8"))
cln       = pd.read_csv("data/w3_logistics_demand_clean.csv", parse_dates=["date"])
pred      = pd.read_csv("data/w3_test_predictions_h1.csv", parse_dates=["date"])
pred["festival_event"] = pred["festival_event"].fillna("None")

df_lt     = pd.read_csv("tables/lead_time_empirical.csv")
df_cal    = pd.read_csv("tables/input_calibration_summary.csv")
df_mat    = pd.read_csv("tables/inv_scenario_matrix.csv")
df_pt     = pd.read_csv("tables/inv_policy_pairwise_tests.csv")
df_lane   = pd.read_csv("tables/inv_lane_breakdown_e0_e5.csv")
df_reps   = pd.read_csv("data/inv_replication_costs.csv")
df_tr     = pd.read_csv("data/sample_trace_P1_vs_P4.csv", parse_dates=["date"])
df_fp     = pd.read_csv("tables/w4_footprint_stochastic.csv")
df_fp_rep = pd.read_csv("data/w4_footprint_reps.csv")
df_des    = pd.read_csv("tables/des_dock_scenarios.csv")
df_des_hr = pd.read_csv("data/des_hourly_wait_profile.csv")
df_vrp    = pd.read_csv("tables/vrp_routing_scenarios.csv")
df_vrp_r  = pd.read_csv("data/vrp_rep_metrics.csv")
vrp_json  = json.load(open("data/vrp_route_sample.json", encoding="utf-8"))

# ==============================================================================
# PART 1: OAT Sensitivity Tornado on P4_Adaptive_Festive (E5_Perfect_Storm)
# ==============================================================================
lanes = sorted(cfg["lane_stats"].keys())
L, T = len(lanes), 184
dates = sorted(pred["date"].unique())
mu_hgb = np.zeros((L, T))
rain_mm = np.zeros((L, T))
is_diwali = np.zeros((L, T), dtype=bool)
is_pre_fest = np.zeros((L, T), dtype=bool)
is_oct_out = np.array([pd.Timestamp("2025-10-12") <= d <= pd.Timestamp("2025-10-25") for d in dates])
cu_a, h_a, k_a, fr_a, rn_a, rd_a, ld_mu, ld_sig, ld_avg, lw_mu, lw_sig, z4_a = [np.zeros(L) for _ in range(12)]
hub_list = []
for li, lid in enumerate(lanes):
    ls = cfg["lane_stats"][lid]; hub, cat = ls["hub"], ls["category"]; hub_list.append(hub)
    g = pred[(pred["hub"]==hub)&(pred["category"]==cat)].sort_values("date")
    mu_hgb[li] = g["pred_hgb"].values; rain_mm[li] = g["rainfall_mm"].values
    is_diwali[li] = np.isin(g["festival_event"].values, ["Diwali_Window", "Navratri_Festive"])
    for ti in range(T):
        if is_diwali[li, ti:min(T, ti+14)].any(): is_pre_fest[li, ti] = True
    cu_a[li] = ls["cu_inr"]; h_a[li] = ls["co_inr"]/cfg["daily_holding_divisor"]
    k_a[li] = cfg["order_fixed_inr"][cat]; fr_a[li] = cfg["base_freight_per_u"][cat]
    rn_a[li] = ls["hgb_resid_std_normal"]; rd_a[li] = max(ls["hgb_resid_std_diwali"], ls["hgb_resid_std_normal"])
    ld = cfg["lt_params"][hub]["dry"]; lw = cfg["lt_params"][hub]["heavy_rain"]
    ld_mu[li], ld_sig[li], ld_avg[li] = ld["mu_log"], ld["sigma_log"], ld["mean"]
    lw_mu[li], lw_sig[li] = lw["mu_log"], lw["sigma_log"]
    z4_a[li] = 2.33 if cat == "Pharma_ColdChain" else 1.88

mean_d = mu_hgb.mean(axis=1)
eoq_a = np.maximum(np.round(np.sqrt(2.0*k_a*mean_d/np.maximum(h_a,0.05))), mean_d*2.0)
south_mask = np.array([h in ("Chennai_South","Bengaluru_Central") for h in hub_list])

N_S = 300
rng_s = np.random.default_rng(999111)
zd = rng_s.standard_normal((N_S, L, T))
ur = rng_s.random((N_S, L, T))
zl = rng_s.standard_normal((N_S, L, T))

def run_p4_e5(cu_m=1.0, co_m=1.0, surge=1.30, ltwet_m=1.35, sig_m=1.40, out_cap=0.50, fuel_m=1.25):
    dm = np.where(is_diwali, mu_hgb * surge, mu_hgb)
    ds = np.where(is_diwali, rd_a[:, None] * sig_m, rn_a[:, None] * (sig_m / 1.40))
    dem = np.maximum(0.0, np.round(dm[None,:,:] + zd * ds[None,:,:]))
    p_w = np.where(rain_mm > 15.0, 0.95, np.where(np.array([d.month<=11 for d in dates])[None,:], 0.06, 0.0))
    wet = ur < p_w[None,:,:]
    lm = np.where(wet, lw_mu[None,:,None] + np.log(ltwet_m), ld_mu[None,:,None])
    ls_ = np.where(wet, lw_sig[None,:,None] * 1.40, ld_sig[None,:,None])
    lt = np.clip(np.rint(np.exp(lm + ls_*zl)).astype(np.int32), 1, 10)
    oh = np.broadcast_to(np.round(mean_d*4.5)[None,:], (N_S, L)).copy()
    pipe = np.zeros((N_S, L, T+12)); intr = np.zeros((N_S, L))
    t_unm = np.zeros((N_S, L)); t_oh = np.zeros((N_S, L)); t_ord = np.zeros((N_S, L)); t_ou = np.zeros((N_S, L))
    for t in range(T):
        arr = pipe[:,:,t]; oh += arr; intr -= arr
        dt = dem[:,:,t]; sv = np.minimum(oh, dt); unm = dt - sv; oh -= sv
        t_unm += unm; t_oh += oh
        invp = oh + intr
        wt = rain_mm[:,t] > 15.0
        lme = np.where(wt, ld_avg*1.38, ld_avg); lse = np.where(wt, 0.65, 0.36)
        sde = np.where(is_diwali[:,t], rd_a, rn_a); pm = np.where(is_pre_fest[:,t], 1.22, 1.0)
        st = np.round(mu_hgb[:,t:min(T,t+4)].mean(axis=1)*lme*pm + z4_a*np.sqrt(lme*sde**2 + (mu_hgb[:,t]*pm)**2*lse**2))[None,:]
        St = st + np.round(eoq_a * np.where(is_pre_fest[:,t], 1.10, 1.0))[None,:]
        qo = np.where(invp <= st, np.maximum(eoq_a[None,:]*0.5, St - invp), 0.0)
        qa = qo.copy()
        if is_oct_out[t]: qa[:, south_mask] = np.round(qa[:, south_mask] * out_cap)
        t_ord += (qo > 0.5); t_ou += qa; intr += qa
        for klt in range(1, 11):
            mk = (lt[:,:,t] == klt) & (qa > 0)
            if mk.any(): pipe[:,:,t+klt] += np.where(mk, qa, 0.0)
    tot = (t_oh*(h_a*co_m)[None,:] + t_ord*k_a[None,:] + t_unm*(cu_a*cu_m)[None,:] + t_ou*(fr_a*fuel_m)[None,:]).sum(axis=1)/1e5
    return float(tot.mean())

base_p4_e5 = run_p4_e5()
sens_specs = [
    ("Diesel / Freight Rate (±20%)",   dict(fuel_m=1.00), dict(fuel_m=1.50)),
    ("Diwali Demand Surge (1.10×–1.50×)",dict(surge=1.10), dict(surge=1.50)),
    ("South Plant Outage (70%–30% Cap)", dict(out_cap=0.70), dict(out_cap=0.30)),
    ("Stockout Penalty cu (±25%)",       dict(cu_m=0.75),  dict(cu_m=1.25)),
    ("Heavy-Rain LT Mult (1.15×–1.55×)", dict(ltwet_m=1.15), dict(ltwet_m=1.55)),
    ("Holding Cost co (±25%)",           dict(co_m=0.75),  dict(co_m=1.25)),
    ("Demand Error SD (±20%)",           dict(sig_m=1.12), dict(sig_m=1.68)),
]
sens_rows = []
for lbl, lo_kw, hi_kw in sens_specs:
    cl = run_p4_e5(**lo_kw); ch = run_p4_e5(**hi_kw)
    sens_rows.append({"driver": lbl, "base_lakh": round(base_p4_e5,2), "low_lakh": round(cl,2), "high_lakh": round(ch,2),
                      "delta_low": round(cl - base_p4_e5, 2), "delta_high": round(ch - base_p4_e5, 2), "swing_lakh": round(abs(ch - cl), 2)})
df_sens = pd.DataFrame(sens_rows).sort_values("swing_lakh", ascending=True).reset_index(drop=True)
df_sens.to_csv("tables/sensitivity_tornado.csv", index=False)

# Kruskal-Wallis test across 4 policies in E0 and E5
kw_summary = []
for en in ["E0_Normal_H2", "E1_Diwali_Surge30", "E2_Monsoon_Delay", "E5_Perfect_Storm"]:
    glist = [df_reps[(df_reps["env"]==en)&(df_reps["policy"]==p)]["cost_lakh"].values for p in ["P1_Static_sQ","P2_Forecast_sS_HGB","P3_Newsvendor_Qopt","P4_Adaptive_Festive"]]
    h_st, p_kw = stats.kruskal(*glist)
    kw_summary.append({"env": en, "kruskal_H": round(float(h_st), 1), "p_value": "<1e-300" if p_kw < 1e-300 else f"{p_kw:.2e}"})
pd.DataFrame(kw_summary).to_csv("tables/kruskal_policy_tests.csv", index=False)

# ==============================================================================
# FIG 01: Empirical Calibration — Dry vs Heavy Rain Lead Times & H2 Rain / MAPE
# ==============================================================================
fig = plt.figure(figsize=(12.6, 5.2))
fig.patch.set_facecolor("white")
gs = gridspec.GridSpec(1, 3, figure=fig, left=0.06, right=0.97, top=0.80, bottom=0.17, width_ratios=[1.15, 1.15, 1.15], wspace=0.33)

for ci, (hub_k, hub_ttl) in enumerate([("Mumbai_West", "A. Mumbai West Lead-Time Shift"), ("Chennai_South", "B. Chennai South Lead-Time Shift")]):
    ax = fig.add_subplot(gs[0, ci])
    x_grid = np.linspace(0.7, 5.8, 250)
    for rf, reg, col, lbl in [(False, "dry", TEAL, "Dry Days (≤15 mm)"), (True, "heavy_rain", CORAL, "Heavy Rain (>15 mm)")]:
        sub_v = cln[(cln["hub"]==hub_k) & ((cln["rainfall_mm"]>15.0)==rf)]["lead_time_days"].values
        row_p = df_lt[(df_lt["hub"]==hub_k) & (df_lt["regime"]==reg)].iloc[0]
        ax.hist(sub_v, bins=26, density=True, alpha=0.28, color=col, edgecolor="white")
        pdf = stats.lognorm.pdf(x_grid, s=row_p["sigma_log"], scale=np.exp(row_p["mu_log"]))
        ax.plot(x_grid, pdf, color=col, lw=2.3, label=f"{lbl}\nμ={row_p['mean']:.2f}d | P95={row_p['p95']:.2f}d")
        ax.axvline(row_p["mean"], color=col, ls="--", lw=1.1)
    ax.set_xlabel("Lead Time (Days)"); ax.set_ylabel("Density" if ci==0 else "")
    ax.set_xlim(0.7, 5.6); ax.set_title(hub_ttl, color=NAVY, loc="left", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax.grid(True, axis="y")

# Panel C: Hub x Category HGB MAPE Heatmap (H2 2025)
ax = fig.add_subplot(gs[0, 2])
piv = df_cal.pivot(index="hub", columns="category", values="hgb_mape_pct")
piv = piv[["FMCG_Express", "Pharma_ColdChain", "Apparel_Retail", "Electronics"]]
im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=5, vmax=15)
ax.set_xticks(range(4)); ax.set_xticklabels(["FMCG", "Pharma", "Apparel", "Elec."], fontsize=7.8, fontweight="bold")
ax.set_yticks(range(4)); ax.set_yticklabels([h.replace("_", "\n") for h in piv.index], fontsize=7.3, fontweight="bold")
for i in range(4):
    for j in range(4):
        val = piv.values[i, j]
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white" if val > 10.5 else NAVY)
cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.04); cbar.ax.tick_params(labelsize=7.0); cbar.set_label("MAPE (%)", fontsize=7.5)
ax.set_title("C. W3 HistGBR H2 Error (Mean 10.04%)", color=NAVY, loc="left", pad=7)

fig.suptitle("Empirical Input Calibration: Weather-Driven Lead-Time Fits & Forecast Accuracy", fontsize=13.0, fontweight="bold", color=NAVY, y=0.96)
fig.text(0.5, 0.90, "Log-Normal fits calibrated on 17,536 records (2023–2025). Rainfall↔Lead Time r = 0.640; Port Congestion↔Lead Time r = 0.559.", ha="center", fontsize=8.2, color=SLATE)
add_footer(fig, "Source: Week 3 clean dataset (w3_logistics_demand_clean.csv, n=17,536) & H2 2025 forecasts (SHA-256: 27237eb01e69d033). Heavy rain >15 mm shifts P95 lead times by +1.29d to +1.87d.")
fig.savefig("figures/fig01_empirical_calibration.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 02: 4 Policies x 6 Stress Environments — Expected Cost & Fill Rate
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")

env_order = ["E0_Normal_H2", "E1_Diwali_Surge30", "E2_Monsoon_Delay", "E3_Plant_Outage14d", "E4_Diesel_Shock25", "E5_Perfect_Storm"]
env_short = ["E0\nNormal", "E1\nDiwali+30%", "E2\nMonsoon", "E3\nOutage14d", "E4\nDiesel+25%", "E5\nPerf. Storm"]
pol_order = ["P1_Static_sQ", "P2_Forecast_sS_HGB", "P3_Newsvendor_Qopt", "P4_Adaptive_Festive"]
pol_lbls  = ["P1: Static (s,Q)", "P2: HGB Forecast (s,S)", "P3: Newsvendor Qopt", "P4: Adaptive Festive"]
pol_cols  = [CORAL, INDIGO, AMBER, TEAL]

x = np.arange(len(env_order)); w = 0.195
for pi, (pol, plbl, pcol) in enumerate(zip(pol_order, pol_lbls, pol_cols)):
    sub = df_mat[df_mat["policy"]==pol].set_index("env").loc[env_order]
    xp = x + (pi - 1.5)*w
    ax1.bar(xp, sub["mean_cost_lakh"], width=w*0.92, color=pcol, label=plbl, zorder=3, edgecolor="white")
    err_hi = sub["p95_cost_lakh"].values - sub["mean_cost_lakh"].values
    ax1.errorbar(xp, sub["mean_cost_lakh"], yerr=[np.zeros(6), err_hi], fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=2.0, zorder=4)
ax1.set_xticks(x); ax1.set_xticklabels(env_short, fontsize=7.6, fontweight="bold")
ax1.set_ylabel("184-Day Total Cost (₹ Lakhs, Whisker = P95)")
ax1.set_ylim(0, 610); ax1.set_title("A. Expected H2 Cost & P95 Tail Across 6 Environments", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax1.grid(True, axis="y")

# Panel B: Fill Rate Heatmap (4 policies x 6 environments)
fpiv = df_mat.pivot(index="policy", columns="env", values="fill_rate_pct").loc[pol_order, env_order]
im = ax2.imshow(fpiv.values, cmap="RdYlGn", aspect="auto", vmin=91.0, vmax=100.0)
ax2.set_xticks(range(6)); ax2.set_xticklabels([s.replace("\n", " ") for s in env_short], fontsize=6.9, fontweight="bold", rotation=22, ha="right")
ax2.set_yticks(range(4)); ax2.set_yticklabels(["P1 Static", "P2 HGB", "P3 Qopt", "P4 Adaptive"], fontsize=7.8, fontweight="bold")
for i in range(4):
    for j in range(6):
        v = fpiv.values[i, j]
        ax2.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A" if v > 93.5 else "white")
cb = plt.colorbar(im, ax=ax2, shrink=0.84, pad=0.04); cb.ax.tick_params(labelsize=7.0); cb.set_label("Fill Rate (%)", fontsize=7.5)
ax2.set_title("B. Demand Fill Rate (%) — Target ≥ 97.5%", color=NAVY, loc="left", pad=8)

fig.suptitle("Inventory Policy Comparison: Adaptive Festive Control Dominates Every Environment", fontsize=13.0, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.91, "1,000 CRN replications × 184 days × 16 lanes (Kruskal-Wallis p < 1e-200 in E0, E1, E2, E5). P4 cuts E5 Perfect Storm cost by ₹203.40L (−39.3%).", ha="center", fontsize=8.1, color=SLATE)
add_footer(fig, "Source: Module 2 Monte Carlo Simulation (02_inventory_monte_carlo.py, Seed 20250701). Upper whiskers show P95 tail cost across 1,000 simulated H2 horizons.")
plt.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.17)
fig.savefig("figures/fig02_inventory_scenario_matrix.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 03: Cost Component Decomposition (E0 & E5) + E5 Replication Distributions
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.27})
fig.patch.set_facecolor("white")

# Panel A: Stacked bar for E0 and E5 (8 bars grouped)
labels_c = ["P1\nE0", "P2\nE0", "P3\nE0", "P4\nE0", "P1\nE5", "P2\nE5", "P3\nE5", "P4\nE5"]
xpos = np.array([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6])
rows_c = [df_mat[(df_mat["env"]==en)&(df_mat["policy"]==pl)].iloc[0] for en in ["E0_Normal_H2","E5_Perfect_Storm"] for pl in pol_order]
hold_v = np.array([r["hold_lakh"] for r in rows_c])
ord_v  = np.array([r["order_lakh"] for r in rows_c])
fr_v   = np.array([r["freight_lakh"] for r in rows_c])
stk_v  = np.array([r["stockout_lakh"] for r in rows_c])

ax1.bar(xpos, fr_v, width=0.68, color=NAVY, label="Base Freight")
ax1.bar(xpos, ord_v, bottom=fr_v, width=0.68, color=INDIGO, label="Fixed Ordering")
ax1.bar(xpos, hold_v, bottom=fr_v+ord_v, width=0.68, color=TEAL, label="Holding Cost")
ax1.bar(xpos, stk_v, bottom=fr_v+ord_v+hold_v, width=0.68, color=CORAL, label="Stockout Penalty")
for i, r in enumerate(rows_c):
    ax1.text(xpos[i], r["mean_cost_lakh"] + 8, f"₹{r['mean_cost_lakh']:.0f}L", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY)
ax1.axvline(3.8, color=SLATE, ls="--", lw=1.0)
ax1.text(1.5, 362, "E0: Normal H2", ha="center", fontsize=8.0, fontweight="bold", color=TEAL, bbox=dict(facecolor=L_TEAL, edgecolor=TEAL, lw=0.6, boxstyle="round,pad=0.2"))
ax1.text(6.1, 562, "E5: Perfect Storm", ha="center", fontsize=8.0, fontweight="bold", color=CORAL, bbox=dict(facecolor=L_CORAL, edgecolor=CORAL, lw=0.6, boxstyle="round,pad=0.2"))
ax1.set_xticks(xpos); ax1.set_xticklabels(labels_c, fontsize=7.6, fontweight="bold")
ax1.set_ylim(0, 620); ax1.set_ylabel("Mean 184-Day Cost (₹ Lakhs)")
ax1.set_title("A. Cost Decomposition: Stockout Elimination Drives ROI", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax1.grid(True, axis="y")

# Panel B: Violin/KDE distributions across 1,000 reps in E5 Perfect Storm
e5_data = [df_reps[(df_reps["env"]=="E5_Perfect_Storm")&(df_reps["policy"]==p)]["cost_lakh"].values for p in pol_order]
parts = ax2.violinplot(e5_data, positions=np.arange(4), showmeans=True, showextrema=False, widths=0.68)
for pc, col in zip(parts["bodies"], pol_cols):
    pc.set_facecolor(col); pc.set_edgecolor("white"); pc.set_alpha(0.75)
parts["cmeans"].set_color("#0F172A"); parts["cmeans"].set_linewidth(1.8)
for i, arr in enumerate(e5_data):
    p95 = np.percentile(arr, 95)
    cvar = arr[arr >= p95].mean()
    ax2.scatter([i], [cvar], color="#991B1B", marker="D", s=40, zorder=5, label="CVaR₉₅ Tail Mean" if i==0 else None)
    ax2.text(i, cvar + 10, f"CVaR\n₹{cvar:.0f}L", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#991B1B")
ax2.set_xticks(range(4)); ax2.set_xticklabels(["P1\nStatic", "P2\nHGB", "P3\nQopt", "P4\nAdaptive"], fontsize=7.8, fontweight="bold")
ax2.set_ylabel("Total Cost Distribution (₹ Lakhs)"); ax2.set_ylim(260, 610)
ax2.set_title("B. E5 Cost Spread & CVaR₉₅ Tail (1,000 Replications)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.0); ax2.grid(True, axis="y")

fig.suptitle("Why Adaptive Buffering Pays Back 17.6×: Trading Modest Holding Stock Against Severe Stockouts", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.91, "In E5 Perfect Storm, P4 adds ₹12.81L holding cost over P1 to avoid ₹226.09L of stockout penalties (lower cost in all 1,000 CRN runs).", ha="center", fontsize=8.1, color=SLATE)
add_footer(fig, "Source: Module 2 Monte Carlo Simulation (inv_scenario_matrix.csv & inv_replication_costs.csv). Diamonds mark CVaR₉₅ (mean of worst 5% scenarios).")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14)
fig.savefig("figures/fig03_cost_breakdown_and_cvar.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 04: Sample 184-Day Inventory Trajectory (Chennai Electronics & Pharma, E5)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.0), sharex=True, gridspec_kw={"hspace": 0.30})
fig.patch.set_facecolor("white")

t_p1 = df_tr[(df_tr["env"]=="E5_Perfect_Storm")&(df_tr["policy"]=="P1_Static_sQ")].sort_values("date")
t_p4 = df_tr[(df_tr["env"]=="E5_Perfect_Storm")&(df_tr["policy"]=="P4_Adaptive_Festive")].sort_values("date")

for ax, col_oh, col_s, col_unm, ttl in [
    (ax1, "ce_oh", "ce_s", "ce_unmet", "A. Chennai_South — Electronics On-Hand Stock (cu = ₹950/u, High Value)"),
    (ax2, "cp_oh", "cp_s", "cp_unmet", "B. Chennai_South — Pharma ColdChain On-Hand Stock (cu = ₹520/u, SLA = 2.5d)"),
]:
    ax.axvspan(pd.Timestamp("2025-10-12"), pd.Timestamp("2025-10-25"), color="#FCA5A5", alpha=0.30, label="Oct 12–25: 50% South Plant Outage")
    # Highlight Diwali days
    fest_d = t_p1[t_p1["is_diwali"]]["date"]
    if len(fest_d):
        ax.axvspan(fest_d.min(), fest_d.max(), color="#FDE68A", alpha=0.22, label="Navratri / Diwali Window")
    ax.plot(t_p1["date"], t_p1[col_oh], color=CORAL, lw=1.6, alpha=0.9, label="P1: Static (s,Q) On-Hand")
    ax.plot(t_p4["date"], t_p4[col_oh], color=TEAL, lw=1.8, label="P4: Adaptive Festive On-Hand")
    ax.plot(t_p4["date"], t_p4[col_s], color=NAVY, lw=1.0, ls="--", alpha=0.75, label="P4 Dynamic Reorder Point (sₜ)")
    # Mark stockout events for P1
    so1 = t_p1[t_p1[col_unm] > 0]
    if len(so1):
        ax.scatter(so1["date"], np.zeros(len(so1)), color="#991B1B", marker="v", s=24, zorder=5, label=f"P1 Stockout Days (n={len(so1)})")
    ax.set_ylabel("Units On-Hand"); ax.set_title(ttl, color=NAVY, loc="left", pad=6); ax.grid(True)
    ax.set_ylim(-110, 2100 if "Elec" in ttl else 2200)
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.6)

ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax2.xaxis.set_major_locator(mdates.DayLocator(interval=20))
ax2.set_xlabel("H2 2025 Simulation Date (Replication #0, Common Random Numbers)")
fig.suptitle("Inside a Single Perfect Storm Run: How Pre-Festive Buffering Absorbs Demand & Plant Shocks", fontsize=12.8, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.915, "Single CRN replication trace (E5_Perfect_Storm). P4 ramps reorder point sₜ two weeks before Diwali, slashing Chennai stockout days.", ha="center", fontsize=8.1, color=SLATE)
add_footer(fig, "Source: sample_trace_P1_vs_P4.csv (Rep 0, Seed 20250701). Red triangles on baseline denote days with unmet demand under static P1.")
plt.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.11)
fig.savefig("figures/fig04_sample_trace_chennai.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 05: 16-Lane Fill-Rate Recovery Under E5 Perfect Storm (P1 vs P4)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.28})
fig.patch.set_facecolor("white")

for ax, pol, ttl in [(ax1, "P1_Static_sQ", "A. P1 Static (s,Q) — Fill Rate (%)"), (ax2, "P4_Adaptive_Festive", "B. P4 Adaptive Festive — Fill Rate (%)")]:
    sub = df_lane[(df_lane["env"]=="E5_Perfect_Storm")&(df_lane["policy"]==pol)]
    piv = sub.pivot(index="hub", columns="category", values="fill_rate_pct")
    piv = piv[["FMCG_Express", "Pharma_ColdChain", "Apparel_Retail", "Electronics"]]
    im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=80, vmax=100)
    ax.set_xticks(range(4)); ax.set_xticklabels(["FMCG", "Pharma", "Apparel", "Elec."], fontsize=8.0, fontweight="bold")
    ax.set_yticks(range(4)); ax.set_yticklabels([h.replace("_", "\n") for h in piv.index], fontsize=7.6, fontweight="bold")
    for i in range(4):
        for j in range(4):
            v = piv.values[i, j]
            stk_d = sub[(sub["hub"]==piv.index[i])&(sub["category"]==piv.columns[j])]["stockout_days"].iloc[0]
            ax.text(j, i, f"{v:.1f}%\n({stk_d:.1f}d)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F172A" if v > 87 else "white")
    cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.04); cb.ax.tick_params(labelsize=7.0); cb.set_label("Fill Rate (%)", fontsize=7.5)
    ax.set_title(ttl, color=NAVY, loc="left", pad=8)

fig.suptitle("Where Outages Hit Hardest: 16-Lane Fill Rate & Stockout Days in E5 Perfect Storm", fontsize=12.8, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Cell label shows Mean Fill Rate % (and Mean Stockout Days out of 184). South hubs absorb both Diwali surge and Oct 12–25 plant disruption.", ha="center", fontsize=8.1, color=SLATE)
add_footer(fig, "Source: tables/inv_lane_breakdown_e0_e5.csv (1,000 CRN reps). North/West hubs reach ~99–100% fill under P4 while Chennai/Bengaluru require backup sourcing.")
plt.subplots_adjust(left=0.08, right=0.96, top=0.81, bottom=0.14)
fig.savefig("figures/fig05_lane_fill_rate_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 06: Week 4 MILP Footprints Under 1,000 Stochastic Months (ECDF + Risk-CO2)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")

fp_meta = [
    ("S0_Legacy_4DC",       "S0 Legacy 4-DC",       SLATE,  "--"),
    ("S1_CostOpt_3DC_HYD",  "S1 CostOpt 3-DC (HYD)",CORAL,  "-"),
    ("S4Pt5_Green_3DC_CHE", "S4-Pt5 Green 3-DC (CHE)", TEAL, "-"),
    ("S4Flex_4DC_NAG",      "S4-Flex 4-DC (+Nagpur)", NAVY, "-."),
]
for fn, fl, fc, fls in fp_meta:
    vals = np.sort(df_fp_rep[fn].values)
    cdf = np.arange(1, len(vals)+1) / len(vals) * 100.0
    ax1.plot(vals, cdf, color=fc, ls=fls, lw=2.2, label=fl)
ax1.axhline(95, color="#991B1B", ls=":", lw=1.0)
ax1.text(625, 96.2, "95th Percentile (Worst 5% Threshold)", fontsize=6.7, color="#991B1B", fontweight="bold")
ax1.set_xlabel("Simulated Monthly Total Cost (₹ Lakhs)")
ax1.set_ylabel("Cumulative Probability (%)")
ax1.set_xlim(600, 1080); ax1.set_title("A. Monthly Cost ECDF (Demand, Fuel, CO₂ Tax & Floods)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.0); ax1.grid(True)

# Panel B: Expected CO2 vs CVaR95 Bubble Chart (size = Mean Disruption Cost)
ann_pos = {
    "S0_Legacy_4DC":       (20.0, 978.4, "left"),
    "S1_CostOpt_3DC_HYD":  (28.0, 974.6, "center"),
    "S4Pt5_Green_3DC_CHE": (18.4, 969.3, "left"),
    "S4Flex_4DC_NAG":      (16.0, 975.1, "left"),
}
for fn, fl, fc, _ in fp_meta:
    r = df_fp[df_fp["footprint"]==fn].iloc[0]
    sz = max(95, r["mean_disrupt_lakh"] * 70)
    x0, y0 = r["mean_co2_t_mo"], r["cvar95_lakh"]
    ax2.scatter(x0, y0, s=sz, color=fc, alpha=0.84, edgecolor="white", lw=1.4, zorder=4)
    tx, ty, ha_ = ann_pos[fn]
    ax2.annotate(
        f"{fl}\nCVaR₉₅: ₹{r['cvar95_lakh']:.2f}L | CO₂: {r['mean_co2_t_mo']:.2f}t\nDisrupt: ₹{r['mean_disrupt_lakh']:.2f}L/mo",
        xy=(x0, y0), xytext=(tx, ty), fontsize=6.4, fontweight="bold", color=fc, ha=ha_, va="center",
        arrowprops=dict(arrowstyle="->", color=fc, lw=0.9, shrinkA=3, shrinkB=7),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=BORDER, alpha=0.92),
    )
ax2.set_xlabel("Expected Monthly CO₂ Emissions (Tonnes)")
ax2.set_ylabel("CVaR₉₅ Tail Monthly Cost (₹ Lakhs)")
ax2.set_xlim(11.5, 34.8); ax2.set_ylim(967.8, 980.8)
ax2.set_title("B. Tail Risk vs. Carbon (Bubble = Disruption Cost)", color=NAVY, loc="left", pad=8); ax2.grid(True)

fig.suptitle("Stochastic Audit of Week 4 Network Footprints: Green Knee Delivers Lowest Tail Risk", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "1,000 random months combining demand (±12%), diesel (±14%), carbon tax (₹0–₹6.5k/t), Mumbai floods (18%), & South disruptions (12%).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: tables/w4_footprint_stochastic.csv & data/w4_footprint_reps.csv. S4-Pt5 Green achieves lowest CVaR₉₅ (₹970.69L) & −52.4% CO₂ vs S1; S4-Flex slashes disruption cost by 65%.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14)
fig.savefig("figures/fig06_w4_footprint_stochastic.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 07: Module 3A — DES Dock Scheduling (Chennai_South_DC, 500 reps x 24h)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")

des_plot = [
    ("D0_Baseline_3Docks",       "D0: 3 Docks Unslotted",        CORAL,  "--"),
    ("D2_3Docks_Priority_Appt",  "D2: 3 Docks + Appt & Priority",TEAL,   "-"),
    ("D3_Festive_3Docks_Unprep", "D3: Diwali +40% (Unprepared)", "#991B1B", "-"),
    ("D4_Festive_4Docks_FlexAppt","D4: Diwali +40% (Flex+Appt)", NAVY,   "-."),
]
for sn, sl, sc, sls in des_plot:
    sub = df_des_hr[df_des_hr["scenario"]==sn].sort_values("hour")
    ax1.plot(sub["hour"], sub["mean_wait_min"], color=sc, ls=sls, lw=2.2, label=sl)
ax1.axhline(60, color=AMBER, ls=":", lw=1.2)
ax1.text(0.5, 63, "Detention Penalty Threshold (60 min)", fontsize=6.7, color="#B45309", fontweight="bold")
ax1.set_xticks([0, 4, 8, 12, 16, 20, 23]); ax1.set_xticklabels(["00h", "04h", "08h", "12h", "16h", "20h", "23h"])
ax1.set_xlabel("Hour of Day (24-Hr Dispatch Cycle)")
ax1.set_ylabel("Mean Truck Wait Time (Minutes)")
ax1.set_title("A. Hourly Truck Congestion Profile (500 Replications)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax1.grid(True)

# Panel B: Daily Cost Decomposition (Fixed+Tech vs Detention vs Pharma Penalty)
d_ord = ["D0_Baseline_3Docks","D1_4Docks_AddBay","D2_3Docks_Priority_Appt","D3_Festive_3Docks_Unprep","D4_Festive_4Docks_FlexAppt"]
d_lbl = ["D0\n3-Dock\nBase", "D1\n+1 Bay\n(4 Docks)", "D2\nAppt +\nPriority", "D3\nDiwali\nUnprep.", "D4\nDiwali\nFlex+Appt"]
sd = df_des.set_index("scenario").loc[d_ord]
xd = np.arange(5)
f_v = sd["fixed_plus_tech_inr"].values / 1000.0
dt_v = sd["detention_cost_inr"].values / 1000.0
pp_v = sd["pharma_pen_inr"].values / 1000.0
ax2.bar(xd, f_v, width=0.60, color=NAVY, label="Fixed Bays + Tech/Flex")
ax2.bar(xd, dt_v, bottom=f_v, width=0.60, color=AMBER, label="Truck Detention (>60m)")
ax2.bar(xd, pp_v, bottom=f_v+dt_v, width=0.60, color=CORAL, label="Pharma SLA Penalty (>30m)")
for i in range(5):
    tot_k = f_v[i] + dt_v[i] + pp_v[i]
    ph_b = sd["pharma_breach_pct"].values[i]
    ax2.text(i, tot_k + 2.0, f"₹{tot_k:.1f}k\n(Ph:{ph_b:.1f}%)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=NAVY)
ax2.set_xticks(xd); ax2.set_xticklabels(d_lbl, fontsize=7.0, fontweight="bold")
ax2.set_ylim(0, 118); ax2.set_ylabel("Total Daily Dock Cost (₹ Thousands)")
ax2.set_title("B. Dock Cost & Pharma Cold-Chain Breach Rate", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.7); ax2.grid(True, axis="y")

fig.suptitle("DES Dock Scheduling (Chennai_South_DC): Slotting Beats Concrete; Diwali Needs Flex Bays", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Pure-Python heapq DES (500 reps × 24h). Appointment slotting + Pharma priority (D2) cuts wait 82.8% & saves ₹2,113/day vs D0 — beating a 4th bay (D1).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: Module 3A DES (03_des_dock_and_routing.py, Seed 20251015). Labels show total ₹k/day and Pharma >30-min cold-chain breach %.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.16)
fig.savefig("figures/fig07_des_dock_queuing.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 08: Chennai Last-Mile VRP Route Map (R0 Manual Spaghetti vs R2 2-Opt EV)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.6), gridspec_kw={"wspace": 0.16})
fig.patch.set_facecolor("white")

cat_cols = {"Pharma": CORAL, "Apparel": AMBER, "FMCG": NAVY, "Electronics": TEAL}
cat_mk   = {"Pharma": "^", "Apparel": "s", "FMCG": "o", "Electronics": "D"}
route_pal = [NAVY, TEAL, AMBER, "#7C3AED", CORAL, "#0284C7"]

depot_lat, depot_lon = vrp_json["depot"]
stops_j = vrp_json["stops"]

for ax, rkey, ttl in [
    (ax1, "R0_Diesel_Manual_Base", "A. R0: Manual Sequential Dispatch (Day 0 — Crossing Paths)"),
    (ax2, "R2_MixedEV_2Opt_Green", "B. R2: 2-Opt EV Vans + Dedicated Pharma ColdChain Van"),
]:
    routes = vrp_json["routes"][rkey]
    for ri, r_obj in enumerate(routes):
        pts = r_obj["coords"]
        lats = [p[0] for p in pts]; lons = [p[1] for p in pts]
        rc = CORAL if r_obj["type"] == "PHARMA" else route_pal[ri % len(route_pal)]
        ls = "-" if r_obj["type"] != "PHARMA" else "--"
        ax.plot(lons, lats, color=rc, lw=2.0 if r_obj["type"]=="PHARMA" else 1.65, ls=ls, alpha=0.82,
                label=f"{'Pharma Van' if r_obj['type']=='PHARMA' else f'Van {ri+1}'} ({len(r_obj['stops'])-2} {'stop' if len(r_obj['stops'])-2==1 else 'stops'})")
    # Plot stops
    for st in stops_j:
        sid, sname, lat, lon, scat, _, _ = st
        ax.scatter(lon, lat, s=68, color=cat_cols[scat], marker=cat_mk[scat], edgecolor="white", lw=0.8, zorder=5)
        offsets = {
            "Apollo_Greams":      ( 0.0032,  0.0045, "left"),
            "Nungambakkam_Elec":  (-0.0032,  0.0060, "right"),
            "Fortis_Malar":       ( 0.0032,  0.0055, "left"),
            "Adyar_Depot":        ( 0.0032, -0.0075, "left"),
            "T_Nagar_Retail":     (-0.0032, -0.0030, "right"),
            "Velachery_Phoenix":  ( 0.0030, -0.0070, "left"),
            "MIOT_Hospital":      (-0.0032,  0.0040, "right"),
            "Anna_Nagar_West":    (-0.0032,  0.0040, "right"),
            "Porur_Hub":          ( 0.0030,  0.0030, "left"),
            "Ambattur_Estate":    ( 0.0030,  0.0025, "left"),
            "Mylapore_Clinic":    ( 0.0032,  0.0020, "left"),
        }
        dx, dy, ha_ = offsets.get(sname, (0.0028, 0.0018, "left"))
        ax.text(lon + dx, lat + dy, sname.replace("_", " ").replace("Sholinganallur", "Sholing.").replace("Nungambakkam Elec", "Nungamb. Elec"), fontsize=5.5, color="#0F172A", fontweight="bold", ha=ha_, bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.25))
    # Plot Depot
    ax.scatter([depot_lon], [depot_lat], s=180, color="#991B1B", marker="*", edgecolor="white", lw=1.0, zorder=6)
    ax.text(depot_lon - 0.004, depot_lat - 0.011, "Guindy DC", fontsize=6.8, color="#991B1B", fontweight="bold", ha="right", bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.4))
    ax.set_xlim(80.115, 80.305); ax.set_ylim(12.832, 13.132)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)" if ax==ax1 else "")
    ax.set_title(ttl, color=NAVY, loc="left", pad=8); ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.3)

fig.suptitle("Chennai Metropolitan Last-Mile Routing: Eliminating Backtracking & Isolating Cold-Chain", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.91, "16 real Chennai demand nodes served from Guindy/South DC (haversine × 1.35 road circuity). Triangles = Pharma Hospitals (1.9h SLA).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: data/vrp_route_sample.json (Day 0 sample routes). Dedicated dashed coral van in Panel B isolates all 4 Pharma hospital drops.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.11)
fig.savefig("figures/fig08_chennai_vrp_routes.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 09: Module 3B — Last-Mile Fleet Performance (Cost, CO2 & SLA)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.28})
fig.patch.set_facecolor("white")

r_ord = ["R0_Diesel_Manual_Base", "R1_Diesel_2Opt_Pooled", "R2_MixedEV_2Opt_Green", "R3_NE_Monsoon_DieselStatic", "R4_NE_Monsoon_EV_Dyn"]
r_lbl = ["R0\nDiesel\nManual", "R1\nDiesel\n2-Opt", "R2\nMixed EV\n+ Cold", "R3\nMonsoon\nStatic", "R4\nMonsoon\nEV+Dyn"]
r_cols = [SLATE, INDIGO, TEAL, CORAL, "#0F766E"]
sr = df_vrp.set_index("scenario").loc[r_ord]
xr = np.arange(5)

# Panel A: Daily Cost
axes[0].bar(xr, sr["mean_cost_inr_day"]/1000.0, color=r_cols, width=0.62, edgecolor="white")
for i, v in enumerate(sr["mean_cost_inr_day"]/1000.0):
    axes[0].text(i, v + 0.45, f"₹{v:.1f}k", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=r_cols[i])
axes[0].axvline(2.5, color=SLATE, ls="--", lw=1.0)
axes[0].set_ylim(0, 27.5); axes[0].set_ylabel("Mean Cost / Day (₹ Thousands)")
axes[0].set_title("A. Daily Operating + Penalty Cost", color=NAVY, loc="left", pad=8)

# Panel B: Daily CO2
axes[1].bar(xr, sr["mean_co2_kg_day"], color=r_cols, width=0.62, edgecolor="white")
for i, v in enumerate(sr["mean_co2_kg_day"]):
    axes[1].text(i, v + 1.5, f"{v:.1f} kg", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=r_cols[i])
axes[1].axvline(2.5, color=SLATE, ls="--", lw=1.0)
axes[1].set_ylim(0, 92); axes[1].set_ylabel("CO₂ Emissions / Day (kg)")
axes[1].set_title("B. Daily Last-Mile CO₂ (−68% to −70%)", color=NAVY, loc="left", pad=8)

# Panel C: Overall vs Pharma SLA %
axes[2].bar(xr - 0.19, sr["ontime_all_pct"], width=0.36, color=NAVY, label="All 16 Stops On-Time %")
axes[2].bar(xr + 0.19, sr["pharma_sla_pct"], width=0.36, color=TEAL, label="Pharma 1.9h SLA %")
axes[2].axvline(2.5, color=SLATE, ls="--", lw=1.0)
for i in range(5):
    axes[2].text(i + 0.19, sr["pharma_sla_pct"].values[i] + 1.5, f"{sr['pharma_sla_pct'].values[i]:.0f}%", ha="center", fontsize=6.4, fontweight="bold", color=TEAL)
axes[2].set_ylim(0, 114); axes[2].set_ylabel("On-Time Delivery Rate (%)")
axes[2].set_title("C. Time-Window SLA Compliance", color=NAVY, loc="left", pad=8)
axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.6)

for ax in axes:
    ax.set_xticks(xr); ax.set_xticklabels(r_lbl, fontsize=6.9, fontweight="bold"); ax.grid(True, axis="y")
    ax.text(1.0, ax.get_ylim()[1]*0.95, "H2 Normal", ha="center", fontsize=6.3, color=SLATE, fontweight="bold")
    ax.text(3.5, ax.get_ylim()[1]*0.95, "NE Monsoon", ha="center", fontsize=6.3, color=CORAL, fontweight="bold")

fig.suptitle("Chennai Last-Mile Fleet Scenarios: Electrification + Dynamic Rerouting Win Across All KPIs", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "500 stochastic CRN days each. R4 cuts NE Monsoon cost 35.3%, CO₂ 70.1%, & boosts Pharma SLA from 39.3% → 71.3% vs R3.", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: Module 3B VRP Simulation (vrp_routing_scenarios.csv). EV indirect emissions use 0.068 kg CO₂/km India grid avg; Diesel = 0.245 kg CO₂/km.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.22)
fig.savefig("figures/fig09_vrp_cost_co2_sla.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

# ==============================================================================
# FIG 10: OAT Sensitivity Tornado (E5) + Integrated W3→W4→W5 Value Bridge
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.27})
fig.patch.set_facecolor("white")

ys = np.arange(len(df_sens))
ax1.axvline(0, color=NAVY, lw=1.3, zorder=2)
ax1.barh(ys, df_sens["delta_low"], height=0.58, color=TEAL, label="Favorable Case (−Δ Cost)")
ax1.barh(ys, df_sens["delta_high"], height=0.58, color=CORAL, label="Adverse Case (+Δ Cost)")
for i, r in df_sens.iterrows():
    if r["delta_low"] < -0.5:
        ax1.text(r["delta_low"] - 1.2, i, f"{r['delta_low']:+.1f}L", va="center", ha="right", fontsize=6.6, fontweight="bold", color=TEAL)
    if r["delta_high"] > 0.5:
        ax1.text(r["delta_high"] + 1.2, i, f"{r['delta_high']:+.1f}L", va="center", ha="left", fontsize=6.6, fontweight="bold", color=CORAL)
ax1.set_yticks(ys); ax1.set_yticklabels(df_sens["driver"], fontsize=7.3, fontweight="bold")
ax1.set_xlim(-62, 68); ax1.set_xlabel(f"Δ Mean 184-Day Cost vs. Base (₹{base_p4_e5:.1f}L)")
ax1.set_title("A. OAT Sensitivity Tornado (P4 Under E5 Storm)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax1.grid(True, axis="x")

# Panel B: Annualized Quantified Savings Bridge (W4 + W5 Operational Levers, ₹ Lakhs/yr)
df_des_pt_c = pd.read_csv("tables/des_dock_pairwise_tests.csv")
df_vrp_pt_c = pd.read_csv("tables/vrp_pairwise_tests.csv")
w4_ann_val  = (797.04 - 785.09) * (365.0 / 30.0)
e0_p1_c = df_mat[(df_mat["env"]=="E0_Normal_H2")&(df_mat["policy"]=="P1_Static_sQ")]["mean_cost_lakh"].iloc[0]
e0_p4_c = df_mat[(df_mat["env"]=="E0_Normal_H2")&(df_mat["policy"]=="P4_Adaptive_Festive")]["mean_cost_lakh"].iloc[0]
inv_ann_val = (e0_p1_c - e0_p4_c) * (365.0 / 184.0)
dk_sav_day  = -float(df_des_pt_c[df_des_pt_c["comparison"].str.startswith("D2_")]["cost_diff_inr_day"].iloc[0])
vr_sav_day  = -float(df_vrp_pt_c[df_vrp_pt_c["comparison"].str.startswith("R2_MixedEV_2Opt_Green vs R0")]["cost_diff_inr_day"].iloc[0])
dk_ann_val  = dk_sav_day * 365.0 / 1e5
ev_ann_val  = vr_sav_day * 365.0 / 1e5
levers = [
    ("W4 Network\n(S4 vs S0)", w4_ann_val, TEAL),
    ("W5 Inventory\n(P4 vs P1)", inv_ann_val, NAVY),
    ("W5 Dock\n(D2 vs D0)", dk_ann_val, INDIGO),
    ("W5 EV Fleet\n(R2 vs R0)", ev_ann_val, AMBER),
]
xl = np.arange(len(levers) + 1)
vals_l = [x[1] for x in levers]
bottoms = [0.0, vals_l[0], sum(vals_l[:2]), sum(vals_l[:3])]
for i, (lbl, v, col) in enumerate(levers):
    ax2.bar(i, v, bottom=bottoms[i], width=0.58, color=col, edgecolor="white")
    ax2.text(i, bottoms[i] + v + 6, f"+₹{v:.1f}L", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col if col!=AMBER else "#B45309")
tot_ann = sum(vals_l)
ax2.bar(4, tot_ann, width=0.58, color=CORAL, edgecolor="white")
ax2.text(4, tot_ann + 6, f"₹{tot_ann:.1f}L/yr\n(~₹{tot_ann/100:.2f} Cr)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=CORAL)
ax2.set_xticks(xl); ax2.set_xticklabels([x[0] for x in levers] + ["Combined\nAnnualized*"], fontsize=6.7, fontweight="bold")
ax2.set_ylim(0, tot_ann + 62); ax2.set_ylabel("Estimated Annualized Savings (₹ Lakhs / yr)")
ax2.set_title("B. Indicative W4 + W5 Savings Stack (*Partial Overlap)", color=NAVY, loc="left", pad=8); ax2.grid(True, axis="y")

fig.suptitle("Sensitivity & Executive Impact: Diesel, Surge & Outage Lead Risk; Combined Value ≈ ₹3.39 Cr/yr*", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Tornado varies one driver at a time (300 CRN reps). *Savings stack is illustrative/indicative—W4 & W5 freight/holding pools partially overlap.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, f"Source: tables/sensitivity_tornado.csv & exact pairwise totals: W4 (₹11.95L×365/30), W5 Inv E0 (₹82.90L×365/184), D2 Dock (₹{dk_sav_day:,.0f}×365), R2 Chennai (₹{vr_sav_day:,.0f}×365).")
plt.subplots_adjust(left=0.14, right=0.97, top=0.82, bottom=0.16)
fig.savefig("figures/fig10_sensitivity_tornado_and_roi.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.16); plt.close(fig)

print("04_statistical_analysis_and_figures.py complete! Generated", len(os.listdir("figures")), "PNGs.")
print("\nSensitivity Tornado (sorted by swing):")
print(df_sens.to_string(index=False))
print("\nKruskal-Wallis Policy Tests:")
print(pd.DataFrame(kw_summary).to_string(index=False))
print(f"\nAnnualized indicative check:")
print(f"  W4 S4-Pt5 vs S0 : {(797.04-785.09)*(365/30):.2f} L/yr")
print(f"  W5 P4 vs P1 (E0): {(305.47-222.57)*(365/184):.2f} L/yr")
print(f"  W5 D2 vs D0     : {dk_ann_val:.2f} L/yr (₹{dk_sav_day:,.0f}/d)")
print(f"  W5 R2 vs R0     : {ev_ann_val:.2f} L/yr (₹{vr_sav_day:,.0f}/d)")
print(f"  TOTAL STACK     : {tot_ann:.2f} L/yr")
