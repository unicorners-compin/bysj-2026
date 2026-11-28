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
    from src.netsim import NETWORKS
    folder = figs / "thesis"
    summary = read(folder / "main_results_summary.csv")
    full = {r["network"]: r for r in summary if r["policy"] == "full" and r["budget_level"] == "mid"}
    tables = {1: [dict(network=k, bandwidth_mbps=v.bw_mbps, delay_ms=v.delay_ms, jitter_ms=v.jitter_ms,
                       serialization_ms=v.serialization_ms(), full_mean_ms=full[k]["mean_latency_ms_mean"],
                       full_p95_ms=full[k]["p95_latency_ms_mean"]) for k, v in NETWORKS.items()],
              2: read(folder / "model_accuracy.csv"),
              3: [r for r in read(folder / "exit1_calibration.csv") if r["seed"] == "0" and r["bin_lo"] != "ECE"],
              4: grouped(read(folder / "confidence_measure_comparison.csv"), ["target_exit_ratio", "measure"], ["accuracy"]),
              5: [r for r in read(folder / "params_selected.csv") if r["seed"] in ("0", "shared")]}
    for n, network in enumerate(("good", "medium", "poor"), 6):
        tables[n] = [r for r in summary if r["network"] == network and r["policy"] in ("full", "fixed", "latency_aware", "latency_aware_shared")]
    sweep = [r for r in read(folder / "budget_sweep.csv") if r["network"] == "medium"
             and int(r["budget_ms"]) in (15, 20, 25, 30, 35, 40)]
    tables[9] = grouped(sweep, ["budget_ms", "policy"], ["timeout_rate"])
    ablations = {("medium", "mid"), ("poor", "tight"), ("good", "loose"), ("poor", "loose")}
    tables[10] = [r for r in summary if (r["network"], r["budget_level"]) in ablations and
                  r["policy"] in ("fixed", "conf_only", "feas_only", "latency_aware")]
    metrics = ["accuracy", "ontime_accuracy", "mean_latency_ms", "timeout_rate", "mean_tx_bytes", "exit1_ratio"]
    tables[11] = grouped(read(folder / "k3_relay_results.csv"), ["budget_ms", "policy"], metrics)
    tables[12] = grouped(read(folder / "dynamic_network_results.csv"), ["policy"], metrics)
    tables[13] = read(figs / "compute_timing.csv")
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
