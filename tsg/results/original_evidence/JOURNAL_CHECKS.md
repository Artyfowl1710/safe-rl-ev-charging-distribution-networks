# Latest journal checks

- The journal remains focused on dispatch economics, restoration geometry and empirical feasibility. DSN covers telemetry injection and fail-safe response. Both reuse the charging simulator and projection framework. Keep the related-work disclosure and author approvals in the submission workflow.
- Cost totals are per 48-hour episode. The demand coefficient multiplies the episode peak once, as implemented in pifsrl/env/v2g_env.py.
- The MPC settings are from docs/study_new/review_pack/mpc_*_random.json, under mpc.<variant>.{horizon_steps,replan_every}. The full horizon reaches the end of the episode and replans every four steps. The finite horizons replan every step.
- docs/study_new/review_pack/config_details.json records the no-EV voltage under scaled and published loads. The manuscript now scopes its statement to the archived configuration check. The archived environment code supplies the branch-rating defaults 1.35 and 0.55.
- The nine-page review PDF uses embedded Nimbus Roman via T1 and retains the bibliography. The earlier journal review bundle is included for comparison. Both authors should check disclosures and final reference metadata before submission.
