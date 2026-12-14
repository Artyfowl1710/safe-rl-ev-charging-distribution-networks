"""Regression tests for the manuscript table generators (they read the stored full_cuda / acm_full JSON; skipped if the results are absent)."""
import json, os, subprocess, sys, re
import pytest
D = "docs/study_new/full_cuda"; ACM = "results/acm_full"


@pytest.mark.skipif(not os.path.exists(f"{D}/corrected_reanalysis_reanalysis.json"), reason="full_cuda results not present")
def test_day_ci_is_relative(tmp_path):
    """Regression: the day-paired CI is stored in $/day; it must be divided by the reference mean before being printed as a percentage (an earlier version printed -7828%)."""
    subprocess.run([sys.executable, "scripts/make_ieee_v3_tables.py", "--dir", D, "--out", str(tmp_path)], check=True, env={**os.environ, "PYTHONPATH": "."}, capture_output=True)
    txt = (tmp_path / "summary.md").read_text()
    for m in re.finditer(r"day CI \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", txt):
        assert max(abs(float(m.group(1))), abs(float(m.group(2)))) < 100, m.group(0)
    assert "day CI [-10.36, -5.13]" in txt                       # IEEE-33/JPL random split, matches corrected_reanalysis_reanalysis.md
    for f in ("tab_main.tex", "tab_baselines.tex", "tab_h2h.tex", "tab_cert.tex"):
        assert (tmp_path / f).exists()


@pytest.mark.skipif(not os.path.exists(f"{ACM}/ieee33_jpl/E5.json"), reason="acm_full results not present")
def test_detector_metrics_consistent_with_reported_tpr(tmp_path):
    subprocess.run([sys.executable, "scripts/detector_extra_metrics.py", "--dir", ACM, "--out", str(tmp_path)], check=True, env={**os.environ, "PYTHONPATH": "."}, capture_output=True)
    md = (tmp_path / "detector_metrics.md").read_text()
    blk = md[md.index("## ieee33_jpl"):]
    res = [l for l in blk.splitlines() if l.startswith("| residual |")][0]
    assert "64.1%" in res                                           # equals the 64.13% reported in the generated summary
    for l in blk.splitlines()[:20]:
        if l.startswith("| rule |"): assert float(l.split("|")[3].strip().rstrip("%")) < 5
