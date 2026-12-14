"""Resumable driver for the three GPU experiments requested for the TSG paper (works on Windows, Linux, macOS).

  python scripts/run_gpu_experiments.py                       # all three experiments, 4 worlds, CUDA
  python scripts/run_gpu_experiments.py --exp lag             # only the extended Lagrangian grid
  python scripts/run_gpu_experiments.py --exp deptrain unmet --worlds ieee33_jpl ieee69_jpl
  python scripts/run_gpu_experiments.py --dry-run             # print the commands only
  python scripts/run_gpu_experiments.py --smoke --device cpu  # plumbing check in a few minutes (not for results)

Experiments
  lag       fixed-penalty Lagrangian learners with lambda in {0, 0.03, 0.1, 0.3} (the paper's grid stopped at 0.3), then the same exact QP; saved
            proposed policies are re-evaluated (eval-only), Lagrangian learners are trained fresh (--lag-seeds seeds each).
  deptrain  the residual policy is TRAINED on noisy believed departures (sigma in 15-min steps; default 4 = 60 min), then evaluated on the three
            noise draws used in the paper (777, 1777, 2777).  Same 20 test days; the reference rule and noise draws are identical to the paper's.
  unmet     the policy is retrained from scratch at a different unserved-energy price c_unmet (default 1 and 4; the paper uses 2); the reference rule
            is retuned and costs are reported at the same price used for training.
A finished job leaves <out>/done/<name>.ok and is skipped on re-run.  A failing job is logged and the driver continues.
"""
import argparse, os, subprocess, sys, time, json, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLDS = {"ieee33_jpl": ("ieee33", "jpl", "1.0"), "ieee69_jpl": ("ieee69", "jpl", "1.0"),
          "ieee33_caltech": ("ieee33", "caltech", "0.6"), "ieee69_caltech": ("ieee69", "caltech", "1.0")}
# Reference rule the SAVED policies were trained around (eval-only runs pass --ref-kind; retraining runs re-tune the reference over the full cap grid, no --caps).
REFKIND = {"ieee33_jpl": "safe_uncontrolled", "ieee69_jpl": "safe_uncontrolled", "ieee33_caltech": "edf_cap_0.6", "ieee69_caltech": "safe_uncontrolled"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--exp", nargs="+", default=["lag", "deptrain", "unmet"], choices=["lag", "deptrain", "unmet", "tariff", "refine", "fixrerun"])
ap.add_argument("--worlds", nargs="+", default=list(WORLDS), choices=list(WORLDS))
ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
ap.add_argument("--out", default=os.path.join("results", "gpu_exp"))
ap.add_argument("--lag-seeds", type=int, default=3, help="Lagrangian learners per lambda (the paper used 3)")
ap.add_argument("--lag-lambdas", nargs="+", default=["0.0", "0.03", "0.1", "0.3"])
ap.add_argument("--sigma", nargs="+", default=["4"], help="training/eval departure-noise std in 15-min steps (4 = 60 min, 2 = 30 min)")
ap.add_argument("--draws", nargs="+", default=["777", "1777", "2777"])
ap.add_argument("--unmet", nargs="+", default=["1.0", "4.0"])
ap.add_argument("--tariffs", nargs="+", default=["tariff_csv", "caiso_rtp"], help="price sources for the tariff-retraining experiment")
ap.add_argument("--refine-steps", type=int, default=20)
ap.add_argument("--nseeds", type=int, default=10, help="policy seeds for the proposed method")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--no-cpu-fallback", action="store_true", help="do not retry a job on the CPU after a CUDA out-of-memory error")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
OUT = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
for d in ("logs", "done", "lag", "deptrain", "unmet", "tariff", "refine", "fixrerun", "policies"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
nseeds = 1 if a.smoke else a.nseeds; lag_seeds = 1 if a.smoke else a.lag_seeds

def base(w):
    f, s, _ = WORLDS[w]
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "e2e_pathwise.py"), "--feeder", f, "--site", s, "--margin", "residual", "--nseeds", str(nseeds),
           "--device", a.device, "--threads", str(a.threads)]
    return cmd + (["--smoke"] if a.smoke else [])

jobs = []   # (name, out_json, cmd)
for w in a.worlds:
    cap = WORLDS[w][2]; pol = os.path.join(ROOT, "policies", w)
    if "lag" in a.exp:
        o = os.path.join(OUT, "lag", f"{w}.json")
        jobs.append((f"lag_{w}", o, base(w) + ["--eval-only", "--load-policies", pol, "--baselines", "--baseline-seeds", str(lag_seeds), "--lag-lambdas", *a.lag_lambdas, "--ref-kind", REFKIND[w], "--out", o]))
    if "deptrain" in a.exp:
        for sg in a.sigma:
            pdir = os.path.join(OUT, "policies", f"{w}_sigma{sg}")
            first = True
            for dr in a.draws:
                o = os.path.join(OUT, "deptrain", f"{w}_t{sg}_d{dr}.json")
                if first:   # train with noisy dwell observations and evaluate on the first draw
                    c = base(w) + ["--train-dep-noise", sg, "--dep-noise", sg, "--dep-noise-seed", dr, "--save-policies", pdir, "--out", o]
                    first = False
                else:       # re-evaluate the SAME trained policies on another draw of the test-time noise
                    c = base(w) + ["--eval-only", "--load-policies", pdir, "--train-dep-noise", sg, "--dep-noise", sg, "--dep-noise-seed", dr, "--out", o]
                jobs.append((f"deptrain_{w}_t{sg}_d{dr}", o, c))
    if "tariff" in a.exp:   # retrain from scratch on another retail price; the reference rule is retuned on that price
        for ps in a.tariffs:
            o = os.path.join(OUT, "tariff", f"{w}_{ps}.json")
            jobs.append((f"tariff_{w}_{ps}", o, base(w) + ["--price-source", ps, "--out", o]))
    if "fixrerun" in a.exp:  # re-runs of CPU-sandbox results that were contaminated by the reference-rule bugs or missing (IEEE-69), eval-only on the saved policies
        for lsc in ("1.25", "1.5", "1.75"):
            for mg in ("residual", "none"):
                o = os.path.join(OUT, "fixrerun", f"ls_{w}_{mg}_{lsc}.json")
                jobs.append((f"fix_ls_{w}_{mg}_{lsc}", o, base(w) + ["--margin", mg, "--eval-only", "--load-policies", pol, "--load-shift", lsc, "--ref-kind", REFKIND[w], "--nseeds", "3", "--out", o]))
        o = os.path.join(OUT, "fixrerun", f"tariff_frozen_{w}.json")
        jobs.append((f"fix_tariff_{w}", o, base(w) + ["--eval-only", "--load-policies", pol, "--price-source", "tariff_csv", "--ref-kind", REFKIND[w], "--out", o]))
        o = os.path.join(OUT, "fixrerun", f"terms_{w}.json")
        jobs.append((f"fix_terms_{w}", o, base(w) + ["--eval-only", "--load-policies", pol, "--ref-kind", REFKIND[w], "--out", o]))
        o = os.path.join(OUT, "fixrerun", f"extra2_{w}.json"); f_, s_, _ = WORLDS[w]
        jobs.append((f"fix_extra2_{w}", o, [sys.executable, os.path.join(ROOT, "scripts", "imp_tsg_extra_days_eval.py"), "--feeder", f_, "--site", s_, "--batch", "2", "--nseeds", str(nseeds), "--threads", str(a.threads), "--out", o]))
    if "refine" in a.exp:   # FORESIGHT bound (self) and causal (recent 5 days) per-day refinement of the saved policies
        for mode in ("self", "recent"):
            o = os.path.join(OUT, "refine", f"{w}_{mode}.json")
            jobs.append((f"refine_{w}_{mode}", o, base(w) + ["--eval-only", "--load-policies", pol, "--refine-steps", str(a.refine_steps), "--refine-mode", mode, "--ref-kind", REFKIND[w], "--out", o]))
    if "unmet" in a.exp:
        for cu in a.unmet:
            o = os.path.join(OUT, "unmet", f"{w}_c{cu}.json")
            jobs.append((f"unmet_{w}_c{cu}", o, base(w) + ["--c-unmet", cu, "--out", o]))

if a.device == "cuda" and not a.dry_run:
    try:
        import torch
        if not torch.cuda.is_available(): sys.exit("CUDA is not available to this Python/torch (see WINDOWS_GPU_README.md). Use --device cpu only for smoke tests.")
        p = torch.cuda.get_device_properties(0); print(f"GPU: {p.name}, {p.total_memory/2**30:.1f} GiB, torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    except ImportError: sys.exit("torch is not installed in this environment")

def preflight():
    miss = [d for d in ("pifsrl", "data", "policies", os.path.join("scripts", "e2e_pathwise.py")) if not os.path.exists(os.path.join(ROOT, d))]
    if miss: sys.exit(f"Incomplete code folder: missing {miss} in {ROOT}. Use the FULL kit (TSG_GPU_full_windows.zip), not only the changed files.")
    for m in ("numpy", "scipy", "cvxpy", "osqp", "torch"):
        try: __import__(m)
        except ImportError: sys.exit(f"Python package '{m}' is not installed in this environment. Run:  python -m pip install -r requirements.txt")
if not a.dry_run: preflight()
print(f"{len(jobs)} jobs -> {OUT}", flush=True)
env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(a.threads), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
status = {}
for i, (name, out_json, cmd) in enumerate(jobs, 1):
    okf = os.path.join(OUT, "done", name + ".ok")
    if os.path.exists(okf): print(f"[{i}/{len(jobs)}] {name}: already done, skipping"); status[name] = "skipped"; continue
    print(f"[{i}/{len(jobs)}] {name}\n    " + " ".join(cmd), flush=True)
    if a.dry_run: continue
    t0 = time.time()
    with open(os.path.join(OUT, "logs", name + ".log"), "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0 and a.device == "cuda" and not a.no_cpu_fallback:
        try: oom = "out of memory" in open(os.path.join(OUT, "logs", name + ".log"), encoding="utf-8", errors="ignore").read().lower()
        except OSError: oom = False
        if oom:   # 6 GB cards can run out on the 69-bus twin: retry this job on the CPU (slow, same results up to floating-point differences)
            print("    CUDA out of memory -> retrying this job on the CPU", flush=True)
            cmd2 = [("cpu" if (j > 0 and cmd[j-1] == "--device") else x) for j, x in enumerate(cmd)]
            with open(os.path.join(OUT, "logs", name + "_cpu.log"), "w", encoding="utf-8") as lf:
                rc = subprocess.call(cmd2, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
    ok = rc == 0 and os.path.exists(out_json)
    if ok:
        try: ok = "total_wall_s" in json.load(open(out_json))
        except Exception: ok = False
    status[name] = "ok" if ok else f"FAILED (exit {rc}); see logs/{name}.log"
    if ok: open(okf, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"    -> {status[name]} in {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(status, open(os.path.join(OUT, "status.json"), "w"), indent=1)
if not a.dry_run and not a.smoke:
    subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "summarise_gpu_experiments.py"), OUT], cwd=ROOT, env=env)
bad = [k for k, v in status.items() if v.startswith("FAILED")]
print("failed jobs:", bad if bad else "none"); sys.exit(1 if bad else 0)
