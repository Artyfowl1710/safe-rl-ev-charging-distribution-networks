# Reproducibility details read from the code

## ieee33
```json
{
 "S_base_kW": 1000.0,
 "load_scale": 0.75,
 "vmin_no_EV_exact_AC": {
  "code level (load_scale=0.75)": 0.9782200341713846,
  "100% of the published feeder load": 0.9598510015514033
 },
 "v_limits": [
  0.95,
  1.05
 ],
 "v_sub": 1.03,
 "conn_factor": 0.55,
 "demand_charge_usd_per_kW_day": 1.5,
 "c_unmet_usd_per_kWh": 2.0,
 "eta_ch": 0.95,
 "eta_curv": 0.22,
 "soc_max": 1.0,
 "dt_h": 0.25,
 "horizon": 192,
 "price_usd_per_kWh_min_max_mean": [
  0.26,
  0.59,
  0.32874999999999993
 ],
 "hubs_1indexed": [
  18,
  17,
  16
 ],
 "real_total_capacity_kW": 130.0,
 "ev_load_scale": 2.0
}
```
## ieee69
```json
{
 "S_base_kW": 1000.0,
 "load_scale": 0.75,
 "vmin_no_EV_exact_AC": {
  "code level (load_scale=0.75)": 0.9765405326705063,
  "100% of the published feeder load": 0.9573883701528353
 },
 "v_limits": [
  0.95,
  1.05
 ],
 "v_sub": 1.03,
 "conn_factor": 0.55,
 "demand_charge_usd_per_kW_day": 1.5,
 "c_unmet_usd_per_kWh": 2.0,
 "eta_ch": 0.95,
 "eta_curv": 0.22,
 "soc_max": 1.0,
 "dt_h": 0.25,
 "horizon": 192,
 "price_usd_per_kWh_min_max_mean": [
  0.26,
  0.59,
  0.32874999999999993
 ],
 "hubs_1indexed": [
  27,
  26,
  25
 ],
 "real_total_capacity_kW": 130.0,
 "ev_load_scale": 2.0
}
```
## Cost units and conversion
* Powers are per unit of S_base = 1 MVA = 1000 kW.  Energy cost per step = price[$/kWh] * p[p.u.] * S_base[kW] * dt[h]; unmet energy = (target SoC - SoC at departure) * battery capacity [kWh] at c_unmet $/kWh.
* Demand charge = demand_charge [$/kW-day] * (day peak of the aggregate charging power [kW]); it telescopes to the day peak in the env (v2g_env.step).  Reported 'cost per day' = energy + unmet + demand.
* Real-session episodes: T = 192 steps (48 h) so that sessions starting late in the first day close their accounting; the demand charge is charged once on the 48 h episode peak.
## ACI (pifsrl/safety/adaptive.py, calib.JointACI)
* Two trackers (voltage score, rating-normalised thermal score), each at level alpha/2 (alpha = 0.05 -> 0.025 each); gamma = 0.05; window = 500 scores (deque, oldest dropped).
* Initialisation: alpha_1 = alpha/2; the score window is pre-filled with the calibration-day one-step scores (init_v, init_s from calib.conformal_margins, 8 calibration days).
* margin_t = empirical (1 - alpha_t) quantile of the window, method='higher'; alpha_t is NOT clipped to [0,1]: alpha_t <= 0 -> margin = 1.5 * max(window) (cap), alpha_t >= 1 -> margin = 0.
* Online use during evaluation: the margin is read BEFORE each projection, the score of the executed action is revealed AFTER env.step and appended; the ACI state runs continuously across the 20 test days (not reset per day).
* Voltage score: s_v = max_i |v_AC,i - v_hat,i| (TWO-SIDED, pifsrl/calib.py::step_scores); thermal score: s_s = max_b (S_AC,b - S_hat,b)_+ / S_max,b (one-sided, only the upper limit exists).
* Rows: v_min + tau_v <= v_hat <= v_max - tau_v and S_hat <= (1 - tau_s) S_max (pifsrl/calib.py::_rows_unsatisfied).
