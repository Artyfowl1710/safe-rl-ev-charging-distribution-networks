# TSG manuscript v7 - change log (vs Sir's Overleaf draft)

## Corrections from raw evidence
- "beats full-horizon MPC by 1.8-8.7%" -> "4.5-11.0% of MPC cost in every draw; day-level intervals exclude zero in all 12 world-draw runs" (recomputed from tsg_departure_full_mpc/*.json).
- CI on IEEE-69/Caltech vs best Lagrangian: [-3.45,+0.32] -> [-3.44,+0.28] (lagrangian_audit.json).
- Billing paragraph: two unescaped % signs had commented out half the paragraph in the PDF (statements on dearer cases, re-pricing, served energy). Fixed.
- Pooled 60-day p=0.052 sentence explained; "all eight combinations improve" -> negative point estimate in all eight, intervals exclude zero in seven.
- Extra-days caption now states static margin without ACI.

## Removed (overlap with the separate DSN work, or no verifiable source)
- Mismatch audit (impedance x load grid, V-and-not-F audit), its table and figure, and the DSN citation.
- Component checks on load-scaling ACI coverage, joint-coverage margin construction and residual world-model gains (unverifiable here; overlapping). Replaced by a short twin-fidelity check re-run from scripts/diff_env_poc.py (3.5e-16 synthetic, 2.4e-16 JPL, 2.0e-16 Caltech; autograd 3e-7).
- Tariff/bidirectional pointers to the removed checks.

## Added (new, TSG-specific, evaluation-only)
- Conformal-margin control (with vs without margin, nominal) and background-load-error stress test x{1.25,1.5,1.75} (10 of 12 cells; IEEE-69/Caltech 1.25x and 1.5x-with-margin ran out of memory).
- Supplementary Lagrangian grid extension below 0.3 on IEEE-33/JPL (3 seeds): no improvement, policy 0.2-0.6% cheaper, CIs include zero.

## Softened
- "decisive", "sharpest", "substantially stronger" -> measured wording. Abstract cut from 267 to ~215 words.

## Still open
- AI-usage disclosure (author-written; must name system, sections, extent).
- Billing-term table and its 58-132% share: internally consistent but no raw per-term file in the package.
- Pending (professor / GPU): noisy-departure retraining, c_unmet retraining, Lagrangian extension on the other three worlds.

## v8 additions (evaluation-only, run on 2 CPU cores)
- Second disjoint 40-day batch (IEEE-33/JPL -7.75%, IEEE-69/JPL -2.20%, IEEE-33/Caltech -0.80% [-2.40,+0.37]); IEEE-69/Caltech ran out of memory.
- Tariff shift (frozen policies, TOU-EV-4 file, reference rule unchanged): -9.03% on IEEE-33/JPL but +3.7% to +6.9% on the other three worlds. Reported as a limitation in the abstract, results, discussion and conclusion.
- e2e_pathwise.py gained --price-source; imp_tsg_extra_days_eval.py gained --batch.

## v9
- Corrected "outperforms POCS and TD3 by 9-33%": TD3 (10-seed mean) 9-33%; POCS 2-10% (matched files).
- Added "Where safety and gain come from": raw-reference violation rates, zero violations behind QP for all methods, lower QP cut for policy than reference in all 4 worlds (full_cuda_v7).
- Not used: raw-reference cost for 69/JPL (identical to 33/JPL, 841.2; suspicious).

## v10
- Added data-efficiency paragraph (33/JPL, train days 2/5/10 x 3 seeds; -5.8/-6.7/-6.9% vs -7.8% at 30 days). Raw: results/de/*.json

## v11
- Added amortisation-gap (foresight per-day refinement) paragraph: 33/JPL, 3 seeds, -7.9% -> -10.6%. Code: --refine-steps in e2e_pathwise.py. Raw: results/rf/r20.json

## v12
- Added causal recent-days refinement (null result): 33/JPL, 2 seeds, unchanged. Raw results/rf/recent5.json

## v13
- Billing table re-derived from raw (33/JPL 58%/-4.75%, 69/JPL 132%/+2.4%; results/terms). Added lambda_u retraining (0.5/2/4; results/lu) and cost per delivered kWh.

## v14
- Tariff retraining on 33/JPL: TOU-EV-4 -9.4%, CAISO RTP -10.1% (results/tr).

## v15
- Tariff retraining on 33/Caltech: -1.4% (CI incl. 0), -0.8%. Professor kit added (tariff, refine experiments).

## v16
- Noisy-departure training (33/JPL, sigma=4): noise-trained -3.6/-3.7/-4.0% vs clean-trained -3.5/-3.9/-3.9%; no benefit. Scope sentence updated. results/dn

## v17
- Reframed (safety from QP; learning adds service recovery + peak shaving). New: side-by-side Table (tab_side), mechanism figure (fig_mechanism), robustness map (tab_robust). Removed to fit 10 pages: load-shift/tariff/MPC/dep-noise tables, GOR table, departure figure (numbers kept in text/map).

## v18
- Added 33/Caltech data-efficiency and unmet-price retraining (+4.2%/-1.6%; -5.2%/-3.0%); text and robustness map updated.

## v19
Fixed reference-rule selection (infeasible edf cap), QP-less reference under --margin none, locked caps; withdrew contaminated IEEE-69 load/tariff cells; billing table and figure from 10-seed JSONs. See ../BUGFIX_NOTES.md.

## v22 (structure only; no numbers, tests or claims changed)
Fig. 1 redrawn as a two-lane architecture diagram; Tables II (40 extra days), V (ablations), VI (departure vs MPC), VII (robustness) and the billing table converted to Figs. 2(a), 4, 5, 6 and the text; two tables remain (main, side-by-side). Figures: `make_figs_v21.py`. Overfull box in Eq. (cost) and the `\$` font warning in captions fixed.

## v23 (error list round)
- VI-I p-values fixed (0.019 / 0.009 / 0.011 = 33/JPL, 69/Caltech, 69/JPL; from JSON).
- Foresight: ten-seed numbers (0.42, 1.29, 2.54, 2.75 points); "indicates at least" wording; recent-days refinement "at most 0.45 points" (the "within 0.3" suggestion did not match the data).
- Abstract: full-protocol unmet-price sweep, nominal-load qualifier on zero violations, IEEE-33/Caltech interval includes zero; "simulation testbed".
- New impedance-mismatch paragraph (from full_cuda e2e_*shift*.json): margin does not absorb the error.
- New Table III (heuristics/MPC vs reference), Fig. 3(c) break-even panel, confirmatory-comparisons sentence, two related-work citations (Su 2025, Fan 2024).
- MPC-full labelled "replanning every four steps"; no replan-1 run exists in the files, so the -1.4% [-3.7,+0.8] sentence is unchanged.
- DSN "may overlap" appears only in a docstring; DSN manuscripts state non-overlapping episodes. No change needed.

## v25
- Checked e2e_pathwise.py: all dispatch-cost runs (run_live, line ~184) use the static calibrated margin; ACI runs only in the --cert block and the attack runs. Abstract, Fig. 1 (+caption), Protocol, Sec. II-A and Sec. III-D now say so; ACI described as evaluated separately.

## v26
- Foresight list reordered per world (2.75, 0.42, 2.54, 1.29); abstract keeps 0.4-2.7 (max gain is 2.747, which rounds to 2.7 at one decimal). Recent-days refinement: "at most 0.5 points" (max 0.452).
- Table III: MPC-1 column added; caption "replanning every step"; MPC-full column now the replan-1 values (-2.4, 0.0, +5.5, -4.8) and the 69/Caltech sentence (-1.1% [-3.2, +1.0], 4.8 of 5.8 points). NOTE: these nominal replan-1 numbers were supplied by the author from the terminal log; the JSON files (mpc_full_replan1_<case>.json) are not in this package. Archive them under results/ before submission. Setup no longer distinguishes nominal vs departure MPC replanning.
- Fig. 5 caption: "tuned reference" -> "reference".
- References: bibitem order fixed so [31] (Fan) is cited before [32] (Su).
- 40+40 fresh days (33/Caltech): the 80-day sentence is now an approximate inverse-variance combination (-1.0% [-2.0, -0.03]) because per-day costs were not stored; the untraceable pooled-60-day sentence was removed.
- Impedance paragraph: states static margin; adds ACI certificate-run results (8.2-8.3% at 1.6x on 33/JPL at a cost of $717 -> $1286; 69/JPL unchanged). Reference violation numbers verified against full_cuda/e2e_*shift*.json.

## v27 (full read-through audit)
- Citation numbering: bibitems reordered so first appearance is in order ([20] ACN etc. were out of order).
- Noise-aware retraining sentence now also notes the small gain on IEEE-69/Caltech (0.2-0.6 points).
- Reproducibility sentence no longer promises a SHA-256 manifest / REPRODUCE.md (points to the repository README).
- Billing paragraph punctuation fixed; reference-rule paragraph now says the selection is for the random split (chronological 69/Caltech selects EDF cap 0.35, verified in JSON); legacy v1 protocol clause restored (Fig. 4 row).
- Verified against JSON: test-date gaps (18/21/7 days), first-batch 40-day results and day counts, load-error violation rates, TD3/POCS ranges, reference-rule kinds.
- Trimmed non-numeric sentences to stay at 10 pages.
