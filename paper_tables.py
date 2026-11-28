"""Export chapter 5 tables from one topic's completed experiment directory."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grouped(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, items in groups.items():
        row = dict(zip(keys, group), n=len(items))
        for metric in metrics:
            values = [float(item[metric]) for item in items]
            row[metric + "_mean"] = mean(values)
            row[metric + "_std"] = stdev(values) if len(values) > 1 else 0.0
        result.append(row)
    return result


def early(figs):
    """Chapter 5 tables for topic 01, from the regime experiment only.

    The old thesis-era tables (static good/medium/poor networks, budgets
    10/30/80 ms, figs/thesis/*) were removed together with src/thesis.py:
    that experiment used a different protocol from src/experiment.py and its
    outputs were never committed. Tables now come from the committed regime
    outputs (budgets 12/20/80 ms, three fluctuating regimes).
    """
    summary = read(figs / "regime_budget_summary.csv")
    per_seed = read(figs / "regime_budget_per_seed.csv")
    params = read(figs / "params_selected.csv")
    metrics = ["accuracy", "ontime_accuracy", "deadline_hit_rate", "timeout_rate",
               "mean_latency_ms", "exit1_ratio"]
    tables = {
        1: [{k: r[k] for k in ("regime", "budget_level", "budget_ms", "policy")}
            | {m + "_mean": r[m + "_mean"] for m in metrics} for r in summary],
        2: params,
        3: read(figs / "compute_timing.csv"),
        4: grouped(per_seed, ["regime", "budget_level", "policy"],
                   ["accuracy", "ontime_accuracy", "deadline_hit_rate"]),
    }
    return tables


def recovery(figs):
    from src.defense import SIZES
    rows = [r for r in read(figs / "defense_fault_summary.csv") if r["stage"] == "1" and r["timing"] == "during"]
    return {1: [dict(size=k, records_per_task=v.records_per_task, transform_cost_us=v.transform_cost_us,
                     extra_bytes_per_record=v.wire_payload) for k, v in SIZES.items()],
            2: [{k: r[k] for k in ("size", "policy", "n", "recovery_time_s_mean", "recovery_time_s_std")} for r in rows],
            3: [{k: r[k] for k in ("size", "policy", "n", "duplicate_compute_s_mean", "fault_free_transfer_bytes",
                                   "recovery_load_bytes_mean")} for r in rows if r["size"] == "B"]}


def scheduling(figs):
    from src.des import CONDS
    rows = read(figs / "main_results_summary.csv")
    policies = ("round_robin", "nearest", "least_load", "joint", "joint_migrate")
    sweep = [r for r in read(figs / "theta_sweep.csv") if r["condition"] == "C2"]
    return {1: [dict(condition=k, load=v.rho, near_bw_mbps=v.near_bw_mbps, far_bw_mbps=v.far_bw_mbps)
                for k, v in CONDS.items()],
            2: [r for r in rows if r["condition"] == "C3" and r["policy"] in policies],
            3: [r for r in rows if r["condition"] == "C1" and r["policy"] in policies],
            4: grouped(sweep, ["theta_ms"], ["migrated_ratio", "mig_bytes_ratio", "mean_ct_ms"]),
            5: [r for r in rows if r["condition"] == "C3" and r["policy"] in ("comm_only", "load_only", "joint")]}


if __name__ == "__main__":
    topic, directory = sys.argv[1:]
    work = Path(directory).resolve()
    sys.path.insert(0, str(work))
    tables = {"01": early, "02": recovery, "03": scheduling}[topic](work / "figs")
    dest = work / "figs" / "tables"
    dest.mkdir(exist_ok=True)
    for n, rows in tables.items():
        with (dest / f"table_5_{n:02}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
