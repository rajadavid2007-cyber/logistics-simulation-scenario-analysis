"""
03_des_dock_and_routing.py
Two operational micro-simulation modules for Chennai_South_DC (integrating
Week 4's S4-Pt5 Green Knee South anchor and Week 3's demand/weather profiles):

Module 3A — Discrete-Event Simulation (DES) of Dock Scheduling (pure-Python heapq)
  Simulates 24-hour truck arrivals (non-homogeneous Poisson waves, morning +
  evening peaks, Diwali festive surge, Pharma ColdChain priority queue) across
  5 dock/staffing/scheduling scenarios (D0–D4), 500 replications each.
  Tracks mean & P95 wait time, max queue length, dock utilization,
  detention penalty (>60 min wait), SLA breaches, and total daily dock cost.

Module 3B — Stochastic Last-Mile Vehicle Routing Simulation (Chennai Metro)
  Simulates 16 customer clusters (hospitals/Pharma, malls/Apparel, electronics
  retail, kirana/FMCG) served from Chennai_South_DC using Nearest-Neighbor +
  2-opt local search routing under stochastic traffic, monsoon speed drops,
  and demand variance across 5 fleet/routing scenarios (R0–R4), 500 days each.
  Compares Diesel-only vs. Mixed EV + Dedicated ColdChain vs. Monsoon-Aware
  Dynamic Rerouting.

Outputs:
  tables/des_dock_scenarios.csv
  tables/des_dock_pairwise_tests.csv
  data/des_hourly_wait_profile.csv
  tables/vrp_routing_scenarios.csv
  tables/vrp_pairwise_tests.csv
  data/vrp_route_sample.json
  data/vrp_rep_metrics.csv
"""
import heapq
import json
import math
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

cfg = json.load(open("data/simulation_config.json", encoding="utf-8"))

# ==============================================================================
# MODULE 3A: Pure-Python heapq DES — Chennai_South_DC Dock Scheduling
# ==============================================================================
# Event types: 0 = ARRIVAL, 1 = DEPARTURE (service completion)
N_DES_REPS = 500
SEED_DES = 20251015

# 24-hour arrival rate curve (trucks/hour, sum lambda = 44.8/day; realized mean ~45.6/day)
# Morning inbound/linehaul peak (06:00-10:00) & evening outbound dispatch (16:00-21:00)
BASE_LAMBDA_HR = np.array([
    0.7, 0.5, 0.5, 0.6, 1.1, 1.8,   # 00-05
    2.9, 3.6, 3.4, 2.8, 2.1, 1.7,   # 06-11
    1.5, 1.6, 1.9, 2.4, 3.1, 3.5,   # 12-17
    3.2, 2.4, 1.6, 1.2, 0.9, 0.7,   # 18-23
], dtype=float)  # sum = 44.8 trucks/day

# Hourly dock-slot smoothed curve (D2 & D4 appointment slotting spreads peaks evenly)
FLAT_LAMBDA_HR = np.full(24, BASE_LAMBDA_HR.sum() / 24.0)

DOCK_SCENARIOS = {
    "D0_Baseline_3Docks": dict(
        label="3 Docks, FIFO, Unslotted (Baseline)",
        n_docks=3, appt_slot=False, priority_pharma=False,
        mean_svc_min=52.0, sd_svc_min=16.0, surge_mult=1.00,
        fixed_cost_day=24000.0, flex_cost_day=0.0, tech_cost_day=0.0,
    ),
    "D1_4Docks_AddBay": dict(
        label="4 Docks, FIFO, Unslotted (+1 Bay)",
        n_docks=4, appt_slot=False, priority_pharma=False,
        mean_svc_min=52.0, sd_svc_min=16.0, surge_mult=1.00,
        fixed_cost_day=32000.0, flex_cost_day=0.0, tech_cost_day=0.0,
    ),
    "D2_3Docks_Priority_Appt": dict(
        label="3 Docks, Appt. Slotting + Pharma Priority",
        n_docks=3, appt_slot=True, priority_pharma=True,
        mean_svc_min=44.0, sd_svc_min=12.0, surge_mult=1.00,
        fixed_cost_day=24000.0, flex_cost_day=0.0, tech_cost_day=4500.0,
    ),
    "D3_Festive_3Docks_Unprep": dict(
        label="3 Docks, Diwali +40% Surge (Unprepared)",
        n_docks=3, appt_slot=False, priority_pharma=False,
        mean_svc_min=56.0, sd_svc_min=18.0, surge_mult=1.40,
        fixed_cost_day=24000.0, flex_cost_day=0.0, tech_cost_day=0.0,
    ),
    "D4_Festive_4Docks_FlexAppt": dict(
        label="4 Docks + Flex Temp + Appt. (Diwali +40%)",
        n_docks=4, appt_slot=True, priority_pharma=True,
        mean_svc_min=42.0, sd_svc_min=11.0, surge_mult=1.40,
        fixed_cost_day=24000.0, flex_cost_day=12500.0, tech_cost_day=4500.0,
    ),
}

# Pre-generate common uniform/gamma arrival jitter via fixed seeds per rep for fairness
def generate_arrivals(lambda_hr, surge_mult, seed_int):
    r = np.random.default_rng(seed_int)
    arrivals = []  # (time_min, is_pharma, seq_id)
    seq = 0
    for hr in range(24):
        lam = lambda_hr[hr] * surge_mult
        n_arr = r.poisson(lam)
        if n_arr > 0:
            mins = np.sort(r.uniform(hr * 60.0, (hr + 1) * 60.0, size=n_arr))
            for t_m in mins:
                is_pharma = bool(r.random() < 0.17)  # ~17% trucks carry Pharma_ColdChain
                arrivals.append((float(t_m), is_pharma, seq))
                seq += 1
    return arrivals

def run_dock_des_rep(arrivals, sc, rep_seed):
    r = np.random.default_rng(rep_seed)
    n_docks = sc["n_docks"]
    # Log-normal service times matched to mean & sd
    m, s = sc["mean_svc_min"], sc["sd_svc_min"]
    var_log = math.log(1.0 + (s * s) / (m * m))
    sig_log = math.sqrt(var_log)
    mu_log  = math.log(m) - 0.5 * var_log

    # Min-heap event list: (event_time, event_type, payload)
    # event_type: 1=DEPARTURE first at ties (frees dock), 2=ARRIVAL
    events = []
    for t_a, is_ph, seq in arrivals:
        heapq.heappush(events, (t_a, 2, (is_ph, seq)))

    busy_docks = 0
    wait_q = []  # heap of (priority_key, arr_time, seq, is_ph)
    # priority_key: 0 for Pharma if priority_pharma else 1
    total_busy_time = 0.0
    max_q = 0
    waits_all = []
    waits_pharma = []
    waits_by_hr = [[] for _ in range(24)]
    detention_trucks = 0
    pharma_breach = 0
    pharma_count = 0
    detention_cost = 0.0

    # Track dock-busy area
    while events:
        ev_t, ev_type, payload = heapq.heappop(events)
        if ev_type == 1:
            # Truck finished unloading/loading
            busy_docks -= 1
            if wait_q:
                _, arr_t, seq_j, is_ph_j = heapq.heappop(wait_q)
                busy_docks += 1
                w = max(0.0, ev_t - arr_t)
                waits_all.append(w)
                hr_j = min(23, int(arr_t // 60.0))
                waits_by_hr[hr_j].append(w)
                if w > 60.0:
                    detention_trucks += 1
                    detention_cost += (w - 60.0) * 18.0  # INR 18/min (~INR 1,080/hr detention)
                if is_ph_j:
                    pharma_count += 1
                    waits_pharma.append(w)
                    if w > 30.0:
                        pharma_breach += 1
                svc = float(np.clip(r.lognormal(mu_log, sig_log), 18.0, 150.0))
                # Count busy time overlapping [0, 1440]
                t_end = ev_t + svc
                total_busy_time += max(0.0, min(1440.0, t_end) - min(1440.0, ev_t))
                heapq.heappush(events, (t_end, 1, None))
        else:
            is_ph, seq = payload
            if busy_docks < n_docks:
                busy_docks += 1
                waits_all.append(0.0)
                hr_i = min(23, int(ev_t // 60.0))
                waits_by_hr[hr_i].append(0.0)
                if is_ph:
                    pharma_count += 1
                    waits_pharma.append(0.0)
                svc = float(np.clip(r.lognormal(mu_log, sig_log), 18.0, 150.0))
                t_end = ev_t + svc
                total_busy_time += max(0.0, min(1440.0, t_end) - min(1440.0, ev_t))
                heapq.heappush(events, (t_end, 1, None))
            else:
                pkey = 0 if (sc["priority_pharma"] and is_ph) else 1
                heapq.heappush(wait_q, (pkey, ev_t, seq, is_ph))
                if len(wait_q) > max_q:
                    max_q = len(wait_q)

    wa = np.array(waits_all) if waits_all else np.array([0.0])
    wp = np.array(waits_pharma) if waits_pharma else np.array([0.0])
    util_pct = (total_busy_time / (n_docks * 1440.0)) * 100.0
    pharma_pen = pharma_breach * 2500.0  # INR 2,500 cold-chain excursion risk SLA penalty
    total_cost = sc["fixed_cost_day"] + sc["flex_cost_day"] + sc["tech_cost_day"] + detention_cost + pharma_pen

    hr_means = [np.mean(x) if x else 0.0 for x in waits_by_hr]
    return {
        "n_trucks": len(waits_all),
        "mean_wait_min": float(wa.mean()),
        "p95_wait_min": float(np.percentile(wa, 95)),
        "max_wait_min": float(wa.max()),
        "pharma_mean_wait_min": float(wp.mean()),
        "pharma_breach_pct": (pharma_breach / max(1, pharma_count)) * 100.0,
        "detention_pct": (detention_trucks / max(1, len(waits_all))) * 100.0,
        "max_queue": float(max_q),
        "util_pct": float(util_pct),
        "detention_cost_inr": float(detention_cost),
        "pharma_pen_inr": float(pharma_pen),
        "total_cost_inr": float(total_cost),
        "hr_means": hr_means,
    }

des_rows = []
des_rep_store = {}
hourly_rows = []

for sname, sc in DOCK_SCENARIOS.items():
    lam_vec = FLAT_LAMBDA_HR if sc["appt_slot"] else BASE_LAMBDA_HR
    reps_out = []
    hr_mat = np.zeros((N_DES_REPS, 24))
    for i in range(N_DES_REPS):
        arr = generate_arrivals(lam_vec, sc["surge_mult"], SEED_DES + i * 31)
        out = run_dock_des_rep(arr, sc, SEED_DES + 100000 + i * 17)
        hr_mat[i] = out.pop("hr_means")
        reps_out.append(out)
    dfr = pd.DataFrame(reps_out)
    des_rep_store[sname] = dfr

    for hr in range(24):
        hourly_rows.append({
            "scenario": sname, "hour": hr,
            "mean_wait_min": round(float(hr_mat[:, hr].mean()), 2),
            "p90_wait_min": round(float(np.percentile(hr_mat[:, hr], 90)), 2),
        })

    se_c = dfr["total_cost_inr"].std(ddof=1) / math.sqrt(N_DES_REPS)
    des_rows.append({
        "scenario": sname, "label": sc["label"],
        "n_docks": sc["n_docks"], "appt_slot": int(sc["appt_slot"]),
        "priority_pharma": int(sc["priority_pharma"]), "surge_mult": sc["surge_mult"],
        "mean_trucks_day": round(float(dfr["n_trucks"].mean()), 1),
        "mean_wait_min": round(float(dfr["mean_wait_min"].mean()), 2),
        "p95_wait_min": round(float(dfr["p95_wait_min"].mean()), 2),
        "max_wait_min": round(float(dfr["max_wait_min"].mean()), 2),
        "pharma_mean_wait_min": round(float(dfr["pharma_mean_wait_min"].mean()), 2),
        "pharma_breach_pct": round(float(dfr["pharma_breach_pct"].mean()), 2),
        "detention_pct": round(float(dfr["detention_pct"].mean()), 2),
        "max_queue_trucks": round(float(dfr["max_queue"].mean()), 2),
        "util_pct": round(float(dfr["util_pct"].mean()), 1),
        "fixed_plus_tech_inr": round(sc["fixed_cost_day"] + sc["flex_cost_day"] + sc["tech_cost_day"], 0),
        "detention_cost_inr": round(float(dfr["detention_cost_inr"].mean()), 0),
        "pharma_pen_inr": round(float(dfr["pharma_pen_inr"].mean()), 0),
        "total_cost_inr_day": round(float(dfr["total_cost_inr"].mean()), 0),
        "ci95_lo_inr": round(float(dfr["total_cost_inr"].mean() - 1.96 * se_c), 0),
        "ci95_hi_inr": round(float(dfr["total_cost_inr"].mean() + 1.96 * se_c), 0),
    })

df_des = pd.DataFrame(des_rows)
df_des.to_csv("tables/des_dock_scenarios.csv", index=False)
pd.DataFrame(hourly_rows).to_csv("data/des_hourly_wait_profile.csv", index=False)

# Paired tests: D1/D2 vs D0, D4 vs D3
des_tests = []
for cand, base in [("D1_4Docks_AddBay", "D0_Baseline_3Docks"),
                   ("D2_3Docks_Priority_Appt", "D0_Baseline_3Docks"),
                   ("D4_Festive_4Docks_FlexAppt", "D3_Festive_3Docks_Unprep")]:
    dc = des_rep_store[cand]["total_cost_inr"].values - des_rep_store[base]["total_cost_inr"].values
    dw = des_rep_store[cand]["mean_wait_min"].values - des_rep_store[base]["mean_wait_min"].values
    tc, pc = stats.ttest_rel(des_rep_store[cand]["total_cost_inr"], des_rep_store[base]["total_cost_inr"])
    tw, pw = stats.ttest_rel(des_rep_store[cand]["mean_wait_min"], des_rep_store[base]["mean_wait_min"])
    des_tests.append({
        "comparison": f"{cand} vs {base}",
        "cost_diff_inr_day": round(float(dc.mean()), 0),
        "wait_diff_min": round(float(dw.mean()), 2),
        "t_cost": round(float(tc), 2), "p_cost": "<1e-300" if pc < 1e-300 else f"{pc:.2e}",
        "t_wait": round(float(tw), 2), "p_wait": "<1e-300" if pw < 1e-300 else f"{pw:.2e}",
    })
pd.DataFrame(des_tests).to_csv("tables/des_dock_pairwise_tests.csv", index=False)

# ==============================================================================
# MODULE 3B: Stochastic Last-Mile VRP Routing — Chennai Metro (16 Stops)
# ==============================================================================
# Realistic Chennai metro coordinates anchored around Chennai_South_DC (Guindy node)
DEPOT = (13.0067, 80.2206)  # Guindy / South Chennai Logistics Node
STOPS = [
    # (id, name, lat, lon, category, mean_units, tw_end_hr)
    (1,  "Apollo_Greams",        13.0630, 80.2512, "Pharma",      28, 1.9),
    (2,  "MIOT_Hospital",        13.0213, 80.1846, "Pharma",      24, 1.9),
    (3,  "Fortis_Malar",         13.0085, 80.2582, "Pharma",      22, 1.9),
    (4,  "T_Nagar_Retail",       13.0418, 80.2341, "Apparel",     32, 3.6),
    (5,  "Velachery_Phoenix",    12.9912, 80.2168, "Apparel",     30, 3.8),
    (6,  "Anna_Nagar_West",      13.0850, 80.2101, "FMCG",        44, 4.0),
    (7,  "Porur_Hub",            13.0382, 80.1565, "FMCG",        38, 4.0),
    (8,  "Tambaram_East",        12.9249, 80.1275, "FMCG",        40, 4.2),
    (9,  "OMR_Sholinganallur",   12.9010, 80.2279, "Electronics", 22, 3.5),
    (10, "Adyar_Depot",          13.0012, 80.2565, "FMCG",        36, 4.0),
    (11, "Chromepet_Store",      12.9516, 80.1462, "Apparel",     26, 3.8),
    (12, "OMR_Navalur",          12.8459, 80.2265, "Electronics", 20, 3.5),
    (13, "Mylapore_Clinic",      13.0368, 80.2676, "Pharma",      20, 1.9),
    (14, "Ambattur_Estate",      13.1143, 80.1548, "FMCG",        42, 4.2),
    (15, "Nungambakkam_Elec",    13.0569, 80.2425, "Electronics", 18, 3.5),
    (16, "Medavakkam_Market",    12.9171, 80.1923, "Apparel",     24, 3.8),
]
WT_CAT = {"FMCG": 4.2, "Apparel": 1.4, "Electronics": 3.5, "Pharma": 1.8}

def haversine_road_km(p1, p2, circuity=1.35):
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 6371.0 * 2.0 * math.asin(math.sqrt(a)) * circuity

ALL_PTS = [DEPOT] + [(s[2], s[3]) for s in STOPS]
N_PTS = len(ALL_PTS)
DIST = np.zeros((N_PTS, N_PTS))
for i in range(N_PTS):
    for j in range(N_PTS):
        DIST[i, j] = haversine_road_km(ALL_PTS[i], ALL_PTS[j])

def route_distance(seq):
    if not seq:
        return 0.0
    d = DIST[0, seq[0]]
    for k in range(len(seq) - 1):
        d += DIST[seq[k], seq[k + 1]]
    return d + DIST[seq[-1], 0]

def two_opt(seq):
    best = list(seq)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j+1][::-1] + best[j+1:]
                if route_distance(cand) + 1e-6 < route_distance(best):
                    best = cand
                    improved = True
    return best

def build_routes_greedy(stop_indices, demands_kg, cap_kg, use_2opt=True, pharma_first_in_route=False):
    # Greedy Nearest-Neighbor construction with optional 2-opt improvement and Pharma-first ordering
    remaining = set(stop_indices)
    routes = []
    while remaining:
        cur = 0
        load = 0.0
        r = []
        while remaining:
            cand = [idx for idx in remaining if load + demands_kg[idx - 1] <= cap_kg]
            if not cand:
                break
            if pharma_first_in_route:
                ph_cand = [idx for idx in cand if STOPS[idx - 1][4] == "Pharma"]
                pool = ph_cand if ph_cand else cand
            else:
                pool = cand
            nxt = min(pool, key=lambda idx: DIST[cur, idx])
            r.append(nxt)
            load += demands_kg[nxt - 1]
            remaining.remove(nxt)
            cur = nxt
        if not r:
            r = [remaining.pop()]
        if use_2opt and len(r) >= 3:
            # If pharma_first_in_route, optimize pharma prefix & general suffix separately or full route keeping earliest pharma
            r = two_opt(r)
            if pharma_first_in_route and any(STOPS[x-1][4] == "Pharma" for x in r):
                # Re-orient cycle so Pharma stops are visited near depot start
                rev = r[::-1]
                def ph_score(sq):
                    return sum(pos for pos, x in enumerate(sq) if STOPS[x-1][4] == "Pharma")
                if ph_score(rev) < ph_score(r):
                    r = rev
        routes.append(r)
    return routes

def build_dispatch_manual_nn(stop_indices, demands_kg, cap_kg):
    # Unoptimized manual dispatcher: assigns sequentially by zone/ID order (common in SME depots)
    ordered = list(stop_indices)
    routes = []
    cur_r, load = [], 0.0
    for idx in ordered:
        if cur_r and load + demands_kg[idx - 1] > cap_kg:
            routes.append(cur_r); cur_r, load = [], 0.0
        cur_r.append(idx); load += demands_kg[idx - 1]
    if cur_r:
        routes.append(cur_r)
    return routes

# Fleet/routing scenarios (R0-R2 at normal H2 Chennai rain p=0.223; R3-R4 at NE Monsoon peak p=0.435)
VRP_SCENARIOS = {
    "R0_Diesel_Manual_Base": dict(
        label="Diesel Fleet, Manual Sequential (H2 Normal)",
        mode="manual", use_2opt=False, ev_share=0.0, pharma_ded=False, rain_reroute=False, rain_prob=0.223,
    ),
    "R1_Diesel_2Opt_Pooled": dict(
        label="Diesel Fleet, NN + 2-Opt + Pharma-First (H2)",
        mode="nn", use_2opt=True, ev_share=0.0, pharma_ded=False, rain_reroute=False, rain_prob=0.223,
    ),
    "R2_MixedEV_2Opt_Green": dict(
        label="Mixed EV (~79% EV) + ColdChain (H2)",
        mode="nn", use_2opt=True, ev_share=1.0, pharma_ded=True, rain_reroute=False, rain_prob=0.223,
    ),
    "R3_NE_Monsoon_DieselStatic": dict(
        label="NE Monsoon: Diesel Manual Unadjusted (p=43.5%)",
        mode="manual", use_2opt=False, ev_share=0.0, pharma_ded=False, rain_reroute=False, rain_prob=0.435,
    ),
    "R4_NE_Monsoon_EV_Dyn": dict(
        label="NE Monsoon: Mixed EV + Dynamic Reroute (p=43.5%)",
        mode="nn", use_2opt=True, ev_share=1.0, pharma_ded=True, rain_reroute=True, rain_prob=0.435,
    ),
}

N_VRP_DAYS = 500
rng_vrp = np.random.default_rng(20251101)
vrp_rows = []
vrp_rep_rows = []
vrp_rep_store = {}
sample_routes = {}

# Shared CRN draws across all scenarios
z_vdem  = rng_vrp.normal(1.0, 0.16, (N_VRP_DAYS, len(STOPS)))
u_vrain = rng_vrp.random((N_VRP_DAYS,))
z_vspd  = rng_vrp.lognormal(0.0, 0.16, (N_VRP_DAYS,))

for rname, rc in VRP_SCENARIOS.items():
    d_costs, d_kms, d_co2, d_sla, d_ontime, d_veh = [], [], [], [], [], []
    for day in range(N_VRP_DAYS):
        dem_kg = np.array([
            max(10.0, STOPS[k][5] * z_vdem[day, k]) * WT_CAT[STOPS[k][4]]
            for k in range(len(STOPS))
        ])
        is_wet = (u_vrain[day] < rc["rain_prob"])
        # Realistic Chennai metro avg speed: 20.5 km/h dry, 11.8 km/h heavy NE monsoon waterlogging
        base_spd = (11.8 if is_wet else 20.5) / z_vspd[day]
        # Waterlogged corridor detour penalty (dynamic rerouting avoids worst arterial choke points)
        detour_mult = (1.22 if (is_wet and not rc["rain_reroute"]) else (1.07 if is_wet else 1.00))

        if rc["mode"] == "manual":
            gen_routes = build_dispatch_manual_nn([s[0] for s in STOPS], dem_kg, cap_kg=420.0)
            routes = [("MIXED", r) for r in gen_routes]
        elif rc["pharma_ded"]:
            # Dedicated priority Pharma cold-chain van + general routes (400 kg EV/Diesel pool)
            ph_idx = [s[0] for s in STOPS if s[4] == "Pharma"]
            ot_idx = [s[0] for s in STOPS if s[4] != "Pharma"]
            ph_routes = build_routes_greedy(ph_idx, dem_kg, cap_kg=300.0, use_2opt=True, pharma_first_in_route=True)
            ot_routes = build_routes_greedy(ot_idx, dem_kg, cap_kg=400.0, use_2opt=True, pharma_first_in_route=False)
            routes = [("PHARMA", r) for r in ph_routes] + [("GENERAL", r) for r in ot_routes]
        else:
            gen_routes = build_routes_greedy([s[0] for s in STOPS], dem_kg, cap_kg=420.0, use_2opt=rc["use_2opt"], pharma_first_in_route=True)
            routes = [("MIXED", r) for r in gen_routes]

        if day == 0 and rname in ("R0_Diesel_Manual_Base", "R2_MixedEV_2Opt_Green"):
            sample_routes[rname] = [
                {"type": rt, "stops": [0] + sq + [0],
                 "names": ["Chennai_South_DC"] + [STOPS[idx-1][1] for idx in sq] + ["Chennai_South_DC"],
                 "coords": [ALL_PTS[0]] + [ALL_PTS[idx] for idx in sq] + [ALL_PTS[0]]}
                for rt, sq in routes
            ]

        tot_km = 0.0
        tot_cost = 0.0
        tot_co2 = 0.0
        late_stops = 0
        pharma_late = 0
        n_pharma_stops = 4

        for rtype, sq in routes:
            if rc["ev_share"] > 0 and rtype == "GENERAL":
                is_ev = True  # all general-cargo optimized Chennai urban vans electrified
            else:
                is_ev = False

            km_route = route_distance(sq) * detour_mult
            if is_ev:
                # EV cargo van (e.g., Euler/Tata Ace EV class): higher fixed amortized lease, much lower energy/km & CO2
                var_c = km_route * 3.80
                fix_c = 1720.0
                co2_r = km_route * 0.068  # India grid-avg indirect emissions
            else:
                p_m = 1.12 if rtype == "PHARMA" else 1.00
                var_c = km_route * 14.80 * p_m
                fix_c = 1650.0 * (1.10 if rtype == "PHARMA" else 1.00)
                co2_r = km_route * 0.245 * p_m

            # Time-window tracking (18 min dwell/unloading per stop in dense Chennai streets)
            cur = 0
            clk_hr = 0.0
            for idx in sq:
                leg_km = DIST[cur, idx] * detour_mult
                eff_spd = base_spd * (1.18 if (is_wet and rc["rain_reroute"]) else 1.00)
                clk_hr += leg_km / max(eff_spd, 6.5) + (0.25 if rc["rain_reroute"] else 0.30)
                if clk_hr > STOPS[idx - 1][6]:
                    late_stops += 1
                    if STOPS[idx - 1][4] == "Pharma":
                        pharma_late += 1
                cur = idx

            tot_km += km_route
            tot_cost += fix_c + var_c
            tot_co2 += co2_r

        pen_c = (late_stops - pharma_late) * 950.0 + pharma_late * 2800.0
        tot_cost += pen_c

        d_costs.append(tot_cost)
        d_kms.append(tot_km)
        d_co2.append(tot_co2)
        d_ontime.append((len(STOPS) - late_stops) / len(STOPS) * 100.0)
        d_sla.append((n_pharma_stops - pharma_late) / n_pharma_stops * 100.0)
        d_veh.append(len(routes))

        vrp_rep_rows.append({
            "scenario": rname, "day": day,
            "cost_inr": round(tot_cost, 1), "km": round(tot_km, 2),
            "co2_kg": round(tot_co2, 2), "ontime_pct": round(d_ontime[-1], 2),
            "pharma_sla_pct": round(d_sla[-1], 2),
        })

    arr_c = np.array(d_costs)
    vrp_rep_store[rname] = {"cost": arr_c, "km": np.array(d_kms), "co2": np.array(d_co2), "sla": np.array(d_sla)}
    se = arr_c.std(ddof=1) / math.sqrt(N_VRP_DAYS)
    vrp_rows.append({
        "scenario": rname, "label": rc["label"],
        "mean_vehicles": round(float(np.mean(d_veh)), 2),
        "ev_fleet_pct": round(float(np.mean([(v - 1.0) / v * 100.0 if rc['ev_share'] > 0 else 0.0 for v in d_veh])), 1),
        "mean_km_day": round(float(np.mean(d_kms)), 2),
        "mean_cost_inr_day": round(float(arr_c.mean()), 0),
        "ci95_lo_inr": round(float(arr_c.mean() - 1.96 * se), 0),
        "ci95_hi_inr": round(float(arr_c.mean() + 1.96 * se), 0),
        "p95_cost_inr_day": round(float(np.percentile(arr_c, 95)), 0),
        "mean_co2_kg_day": round(float(np.mean(d_co2)), 2),
        "ontime_all_pct": round(float(np.mean(d_ontime)), 2),
        "pharma_sla_pct": round(float(np.mean(d_sla)), 2),
        "ann_cost_lakh": round(float(arr_c.mean() * 365 / 1e5), 2),
        "ann_co2_tonnes": round(float(np.mean(d_co2) * 365 / 1000.0), 2),
    })

df_vrp = pd.DataFrame(vrp_rows)
df_vrp.to_csv("tables/vrp_routing_scenarios.csv", index=False)
pd.DataFrame(vrp_rep_rows).to_csv("data/vrp_rep_metrics.csv", index=False)
with open("data/vrp_route_sample.json", "w", encoding="utf-8") as f:
    json.dump({"depot": DEPOT, "stops": STOPS, "routes": sample_routes}, f, indent=2)

# Pairwise tests (apples-to-apples!)
vrp_tests = []
for cand, base in [
    ("R1_Diesel_2Opt_Pooled", "R0_Diesel_Manual_Base"),
    ("R2_MixedEV_2Opt_Green", "R0_Diesel_Manual_Base"),
    ("R2_MixedEV_2Opt_Green", "R1_Diesel_2Opt_Pooled"),
    ("R4_NE_Monsoon_EV_Dyn",  "R3_NE_Monsoon_DieselStatic"),
]:
    dc = vrp_rep_store[cand]["cost"] - vrp_rep_store[base]["cost"]
    dco2 = vrp_rep_store[cand]["co2"] - vrp_rep_store[base]["co2"]
    tc, pc = stats.ttest_rel(vrp_rep_store[cand]["cost"], vrp_rep_store[base]["cost"])
    vrp_tests.append({
        "comparison": f"{cand} vs {base}",
        "cost_diff_inr_day": round(float(dc.mean()), 0),
        "co2_diff_kg_day": round(float(dco2.mean()), 2),
        "co2_diff_pct": round(float(dco2.mean() / vrp_rep_store[base]["co2"].mean() * 100.0), 1),
        "t_cost": round(float(tc), 2), "p_cost": "<1e-300" if pc < 1e-300 else f"{pc:.2e}",
    })
pd.DataFrame(vrp_tests).to_csv("tables/vrp_pairwise_tests.csv", index=False)

print(f"03_des_dock_and_routing.py completed in {time.time() - t0:.2f}s!\n")
print("--- Module 3A: Chennai_South_DC Dock Scheduling (500 reps x 24h) ---")
print(df_des[["scenario","n_docks","mean_wait_min","p95_wait_min","pharma_mean_wait_min","pharma_breach_pct","util_pct","detention_cost_inr","total_cost_inr_day"]].to_string(index=False))
print("\n--- Module 3B: Chennai Last-Mile VRP Routing (500 days x 16 stops) ---")
print(df_vrp[["scenario","mean_vehicles","mean_km_day","mean_cost_inr_day","mean_co2_kg_day","ontime_all_pct","pharma_sla_pct","ann_cost_lakh","ann_co2_tonnes"]].to_string(index=False))
