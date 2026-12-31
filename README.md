# Simulation & Scenario Analysis for Logistics Operations

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Verified%20%26%20Reproducible-2ea44f?style=flat-square)
![Effort](https://img.shields.io/badge/Effort-33.5%20Hours-0A66C2?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-NumPy%20%7C%20SciPy%20%7C%20heapq%20%7C%20Matplotlib-4B5563?style=flat-square)

| Field | Details |
| :--- | :--- |
| **Author** | Rajapandi D — B.E. CSE (2025–2029), Agni College of Technology, Chennai |
| **Program** | Logistics Data Science Analyst Internship (33.5 hrs documented effort) |
| **Report Date** | December 31, 2026 |
| **Primary Deliverable** | [Logistics_Simulation_and_Scenario_Analysis_Report.docx](deliverables/Logistics_Simulation_and_Scenario_Analysis_Report.docx) |
| **Upstream Inputs** | Clean demand dataset (17,536 rows, 2023–2025) & H2 2025 HistGBR forecasts (SHA-256: `27237eb01e69d033`, mean MAPE 10.04%) + MILP network configs |
| **Tech Stack** | Python 3.10, NumPy, pandas, SciPy, `heapq`, Matplotlib, `python-docx` (open-source, no paid solvers) |

---

## Overview

Across four Indian supply-chain zones (`Delhi_NCR`, `Mumbai_West`, `Bengaluru_Central`, `Chennai_South`) and four product categories (`FMCG_Express`, `Apparel_Retail`, `Electronics`, `Pharma_ColdChain`), this project couples **four reproducible Python simulation engines** using empirical randomness, Common Random Numbers (CRN), and multi-scenario stress testing to quantify tail risk, dock queue bottlenecks, and operational resilience.

## Key Highlights

* **Multi-Lane Inventory Monte Carlo (1,000 CRN reps × 184 days × 16 lanes):** `P4_Adaptive_Festive` lowers E0 Normal H2 cost from **₹305.47L to ₹222.57L** (−₹82.90L, −27.1%; fill rate 97.139% → 99.846%) and lowers E5 Perfect Storm cost from **₹518.01L to ₹314.61L** (−₹203.40L, −39.3%; fill rate 91.604% → 97.777%). Adding ₹12.81L of buffer holding cost in E5 avoids ₹226.09L of stockout penalties (**17.65× payback**; lower cost in all 1,000 CRN runs, paired *t* = −360.4, *p* < 1e-300, Cohen's *d* = −11.40).
* **Network Footprint Tail-Risk Audit (1,000 random months):** `S4Pt5_Green_3DC_CHE` delivers the lowest CVaR₉₅ tail cost (**₹970.69L** vs. ₹971.75L for `S1` and ₹977.54L for `S0`) at **14.63 t CO₂/mo** (−52.4% vs. `S1`, +₹0.84L/mo mean premium). Adding Nagpur as an illustrative flexible 4th hub (`S4Flex_4DC_NAG`) reduces mean disruption exposure by ~65% (₹6.03L → ₹2.09L/mo).
* **Discrete-Event Dock Scheduling (`Chennai_South_DC`, pure-Python `heapq`, 500 reps × 24h):** Appointment slotting plus Pharma priority queuing (`D2`) cuts mean truck wait by **82.8%** (16.45 → 2.83 min), slashes Pharma >30-min breaches from **22.00% to 0.73%**, and lowers daily cost from ₹30,809 to ₹28,697 (**−₹2,113/day**, ~₹7.71L/yr)—beating a permanent 4th bay (`D1`: ₹33,177/day). Under a Diwali +40% surge, unprepared 3-bay docks saturate (`D3`: 83.35 min wait, ₹97,705/day), while a flex bay + slotting (`D4`) holds waits at 1.56 min (₹41,018/day).
* **Chennai Last-Mile VRP Routing (500 CRN days × 16 metro stops):** 2-opt optimization (`R1`) cuts diesel distance 27.1% (298.80 → 217.76 km/day) and saves ₹4,786/day vs. manual dispatch (`R0`). Urban EV vans (~79.2% EV) with a dedicated Pharma van (`R2`) cut CO₂ by **68.3%** (73.21 → 23.22 kg/day) and save ₹5,898/day (₹14,998/day total). During NE monsoon peak (*p* = 43.5% heavy rain), dynamic EV rerouting (`R4`) trims cost **35.3%** vs. static diesel (`R3`), cuts CO₂ **70.1%**, and lifts Pharma 1.9h SLA from **39.30% to 71.30%**.
* **Sensitivity Tornado (300 CRN reps, `P4` under E5):** Diesel/freight rate ±20% (₹62.23L swing), Diwali demand surge 1.10×–1.50× (₹58.63L), and heavy-rain lead-time multiplier 1.15×–1.55× (₹58.22L) dominate cost variance—far ahead of demand forecast error SD ±20% (₹2.26L).

---

## Screenshots & Evidence Links

| Preview | Direct Link | Description |
| :---: | :--- | :--- |
| ![Figure 1 Empirical Calibration](figures/fig01_empirical_calibration.png) | [fig01_empirical_calibration.png](figures/fig01_empirical_calibration.png) | MLE Log-Normal lead-time fits (dry ≤15 mm vs. heavy rain >15 mm) for Mumbai West & Chennai South + HistGBR 16-lane MAPE heatmap (mean 10.04%). |
| ![Figure 2 Inventory Scenario Matrix](figures/fig02_inventory_scenario_matrix.png) | [fig02_inventory_scenario_matrix.png](figures/fig02_inventory_scenario_matrix.png) | 184-day expected cost with P95 whiskers and fill-rate heatmap across 4 policies × 6 stress environments (1,000 CRN reps). |
| ![Figure 3 Cost Breakdown and CVaR](figures/fig03_cost_breakdown_and_cvar.png) | [fig03_cost_breakdown_and_cvar.png](figures/fig03_cost_breakdown_and_cvar.png) | Cost decomposition (E0 vs. E5) and E5 replication cost violins with CVaR₉₅ markers showing P4's 17.65× stockout payback. |
| ![Figure 4 Sample Trace Chennai](figures/fig04_sample_trace_chennai.png) | [fig04_sample_trace_chennai.png](figures/fig04_sample_trace_chennai.png) | Single CRN replication (Rep #0) 184-day inventory trace for `Chennai_South` Electronics & Pharma ColdChain under E5 Perfect Storm. |
| ![Figure 5 Lane Fill Rate Heatmap](figures/fig05_lane_fill_rate_heatmap.png) | [fig05_lane_fill_rate_heatmap.png](figures/fig05_lane_fill_rate_heatmap.png) | 16-lane mean fill rate (%) and mean stockout days under E5 comparing `P1_Static_sQ` vs. `P4_Adaptive_Festive`. |
| ![Figure 6 Footprint Stochastic](figures/fig06_w4_footprint_stochastic.png) | [fig06_w4_footprint_stochastic.png](figures/fig06_w4_footprint_stochastic.png) | 1,000-month stochastic ECDF and Expected CO₂ vs. CVaR₉₅ bubble plot auditing the four DC footprints (`S0`, `S1`, `S4-Pt5`, `S4-Flex`). |
| ![Figure 7 DES Dock Queuing](figures/fig07_des_dock_queuing.png) | [fig07_des_dock_queuing.png](figures/fig07_des_dock_queuing.png) | 24-hour mean truck wait curve and daily dock cost stacked bars with Pharma >30-min breach % (`D0`–`D4`, 500 reps). |
| ![Figure 8 Chennai VRP Routes](figures/fig08_chennai_vrp_routes.png) | [fig08_chennai_vrp_routes.png](figures/fig08_chennai_vrp_routes.png) | Day 0 Chennai metro routes from Guindy DC comparing `R0` manual dispatch vs. `R2` 2-opt EV vans + dedicated Pharma van. |
| ![Figure 9 VRP Cost CO2 SLA](figures/fig09_vrp_cost_co2_sla.png) | [fig09_vrp_cost_co2_sla.png](figures/fig09_vrp_cost_co2_sla.png) | Daily operating + penalty cost, CO₂ emissions, and overall vs. Pharma 1.9h SLA compliance across `R0`–`R4`. |
| ![Figure 10 Sensitivity Tornado and ROI](figures/fig10_sensitivity_tornado_and_roi.png) | [fig10_sensitivity_tornado_and_roi.png](figures/fig10_sensitivity_tornado_and_roi.png) | OAT sensitivity tornado on `P4` (E5, 300 CRN reps) and indicative annualized network + simulation value bridge (partial overlap noted). |

---

## Evidence, Logs & Repository Structure

* **Primary Report:** [deliverables/Logistics_Simulation_and_Scenario_Analysis_Report.docx](deliverables/Logistics_Simulation_and_Scenario_Analysis_Report.docx)
* **Config & Ignore:** [requirements.txt](requirements.txt) | [.gitignore](.gitignore)
* **Scripts (`src/`):** [01_calibrate_inputs.py](src/01_calibrate_inputs.py) | [02_inventory_monte_carlo.py](src/02_inventory_monte_carlo.py) | [03_des_dock_and_routing.py](src/03_des_dock_and_routing.py) | [04_statistical_analysis_and_figures.py](src/04_statistical_analysis_and_figures.py)
* **Tables (`tables/` — 13 CSVs):** [input_calibration_summary.csv](tables/input_calibration_summary.csv) | [lead_time_empirical.csv](tables/lead_time_empirical.csv) | [empirical_correlations.csv](tables/empirical_correlations.csv) | [inv_scenario_matrix.csv](tables/inv_scenario_matrix.csv) | [inv_lane_breakdown_e0_e5.csv](tables/inv_lane_breakdown_e0_e5.csv) | [inv_policy_pairwise_tests.csv](tables/inv_policy_pairwise_tests.csv) | [kruskal_policy_tests.csv](tables/kruskal_policy_tests.csv) | [w4_footprint_stochastic.csv](tables/w4_footprint_stochastic.csv) | [des_dock_scenarios.csv](tables/des_dock_scenarios.csv) | [des_dock_pairwise_tests.csv](tables/des_dock_pairwise_tests.csv) | [vrp_routing_scenarios.csv](tables/vrp_routing_scenarios.csv) | [vrp_pairwise_tests.csv](tables/vrp_pairwise_tests.csv) | [sensitivity_tornado.csv](tables/sensitivity_tornado.csv)
* **Data (`data/` — 13 files):** [w3_logistics_demand_clean.csv](data/w3_logistics_demand_clean.csv) | [w3_test_predictions_h1.csv](data/w3_test_predictions_h1.csv) | [w4_distances_dc_to_market.csv](data/w4_distances_dc_to_market.csv) | [w4_distances_plant_to_dc.csv](data/w4_distances_plant_to_dc.csv) | [w4_network_config.json](data/w4_network_config.json) | [w4_optimization_results.json](data/w4_optimization_results.json) | [simulation_config.json](data/simulation_config.json) | [inv_replication_costs.csv](data/inv_replication_costs.csv) | [sample_trace_P1_vs_P4.csv](data/sample_trace_P1_vs_P4.csv) | [w4_footprint_reps.csv](data/w4_footprint_reps.csv) | [des_hourly_wait_profile.csv](data/des_hourly_wait_profile.csv) | [vrp_rep_metrics.csv](data/vrp_rep_metrics.csv) | [vrp_route_sample.json](data/vrp_route_sample.json)

## Reproducibility

```bash
pip install -r requirements.txt
python src/01_calibrate_inputs.py
python src/02_inventory_monte_carlo.py
python src/03_des_dock_and_routing.py
python src/04_statistical_analysis_and_figures.py
```

Deterministic random seeds: `20250701`, `20251015`, `20251101`, `20251201`.

## Scope, Assumptions & Limitations

* **Data Provenance:** Demand and weather histories trace to a calibrated 3-year educational dataset (SHA-256 verified); INR costs reflect representative Indian logistics benchmarks rather than audited ERP ledger entries.
* **Inventory Approximation:** Module 2 models all 16 lanes independently without inter-hub lateral transshipment and treats unmet demand as lost sales / spot expediting (`cu`).
* **Single-Depot VRP & EV Assumptions:** Module 3B covers one metro hub (`Chennai_South` / Guindy, 16 stops, haversine × 1.35 circuity) without live OSRM road graphs or EV charging turnaround windows.
* **Monsoon Rerouting (`R4` vs. `R2`):** `R4` outperforms `R2` despite higher rain probability (43.5% vs. 22.3%) due to dynamic-routing assumptions (1.07× vs. 1.22× detour factor, +18% wet-corridor speed, 15 vs. 18 min dwell). Compare `R4` vs. `R3` for apples-to-apples NE monsoon performance.
* **Rounding & Value-Bridge Overlap:** `S1` component sum (₹783.79L) differs by ₹0.01L from the independently rounded JSON headline (₹783.78L). Gross annualized savings sum to ~₹3.39 Cr/yr, with ~₹2.3–₹2.8 Cr/yr representing a realistic net non-overlapping target.
* **KS Goodness-of-Fit Caveat:** Large dry-day samples (*n* = 3,553–4,191) yield low KS *p*-values from minor rounding/clipping deviations (max KS stat 0.033–0.046); heavy-rain regimes pass cleanly (*p* = 0.183–0.926 except Mumbai *p* = 0.004).