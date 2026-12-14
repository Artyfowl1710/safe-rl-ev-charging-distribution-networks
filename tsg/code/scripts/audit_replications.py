"""Correct E22 zero-violation counts and compare stored reruns without simulation."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results/dsn_new"
RUNS = ROOT.parent / "runs"
TABLE = ROOT / "latex/generated/tab_seeds.tex"
WORLDS = {"IEEE-33/JPL": "ieee33_jpl", "IEEE-33/Caltech": "ieee33_caltech",
          "IEEE-69/JPL": "ieee69_jpl"}
DEPLOYMENTS = {"no QP": "no safety layer", "QP+margin": "QP+margin",
               "full stack": "FULL (ACI+robust+failsafe+floor)"}


def rows(root, world, experiment):
    return json.loads((root / world / f"{experiment}.json").read_text())["rows"]


def indexed(records, fields):
    result = {tuple(json.dumps(r[f]) for f in fields): r for r in records}
    assert len(result) == len(records)
    return result


def main():
    ledger = ["# Replication audit", "",
              "E22 counts require both lower served energy and zero attacked AC violations.",
              "", "| World | Deployment | Count | Input under this directory |",
              "| --- | --- | --- | --- |"]
    table = TABLE.read_text(encoding="utf-8").splitlines()
    world = None
    for i, line in enumerate(table):
        cells = line.split("&")
        if len(cells) != 6 or cells[1].strip() not in DEPLOYMENTS:
            continue
        world = WORLDS[cells[0].strip()] if cells[0].strip() else world
        deployment = cells[1].strip()
        records = [r for r in rows(ARCHIVE, world, "E22")
                   if r["method"] == DEPLOYMENTS[deployment]]
        by_pair = {(r["seed"], r["attack"]): r for r in records}
        seeds = {r["seed"] for r in records}
        assert len(by_pair) == len(records) == 2 * len(seeds) == 10
        paired = [(by_pair[(seed, "none")], by_pair[(seed, "soc-static-0.10")])
                  for seed in seeds]
        assert all(b["served"] > a["served"] for b, a in paired)
        count = sum(a["viol_rate"] == 0 for _, a in paired)
        cells[-1] = re.sub(r"\d+/\d+", f"{count}/{len(seeds)}", cells[-1], count=1)
        table[i] = "&".join(cells)
        ledger.append(f"| {world} | {deployment} | {count}/{len(seeds)} | results/dsn_new/{world}/E22.json |")
    TABLE.write_text("\n".join(table) + "\n", encoding="utf-8")
    ledger.extend(["", "## Independent reruns", "",
                   "Maximum absolute deltas over matched archive and checkpointed rerun cells.",
                   "", "| World and experiment | Matched | Service (pp) | Violation rate (pp) | Cost | Fail-safe duty (pp) |",
                   "| --- | --- | --- | --- | --- | --- |"])
    for world, exp, fields in (
        ("ieee69_jpl", "E22", ("method", "attack", "seed")),
        ("ieee33_caltech", "E23", ("shift", "attack", "calibration")),
    ):
        old = indexed(rows(ARCHIVE, world, exp), fields)
        new = indexed(rows(RUNS, world, exp), fields)
        assert old.keys() == new.keys()
        deltas = []
        for field, factor in (("served", 100), ("viol_rate", 100), ("cost", 1),
                              ("failsafe_active_rate", 100)):
            values = [abs(old[key][field] - new[key][field]) * factor
                      for key in old if field in old[key] and field in new[key]]
            deltas.append(f"{max(values):.6g}" if values else "Unlogged")
        ledger.append(f"| {world} {exp} | {len(old)} | {' | '.join(deltas)} |")
    (ROOT / "REPLICATION_AUDIT.md").write_text("\n".join(ledger) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
