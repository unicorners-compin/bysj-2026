"""Measure coordinator-held state and recovery across three confirmation windows."""
import csv
from collections import defaultdict
from dataclasses import replace
from itertools import product
from statistics import mean, stdev

from .mp_experiment import (COMBOS, FIGS, STRATS, _cfg, plt, run_job,
                            sequential_digest, write_csv, KillSpec)

SIZES = {"A": COMBOS["light"],
         "B": replace(COMBOS["light"], transform_cost_us=120.0),
         "C": COMBOS["heavy"]}
TIMINGS = ("during", "before_confirm", "after_confirm")
METRICS = ("recovery_time_s", "duplicate_compute_s", "state_transfer_bytes",
           "recovery_load_bytes", "retained_checkpoint_bytes", "dedup_entries",
           "dedup_serialized_bytes", "dup_intercepted", "consistent")


def main():
    FIGS.mkdir(exist_ok=True)
    groups = defaultdict(list)
    with (FIGS / "defense_fault_runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for size, combo in SIZES.items():
            expected = sequential_digest(combo)
            for policy in STRATS:
                cfg = replace(_cfg(policy), min_stage_s=0.035)
                free = run_job(combo, cfg)
                if free["digest"] != expected or not free["completed"]:
                    raise RuntimeError("fault-free reference mismatch")
                for stage, timing, seed in product(range(3), TIMINGS, range(5)):
                    fault = KillSpec(0, stage, timing, seed)
                    result = run_job(combo, cfg, fault)
                    ok = (result["completed"] and result["digest"] == expected and
                          result["killed_stage"] == stage and result["victim_exitcode"] not in (None, 0))
                    row = dict(size=size, policy=policy, stage=stage, timing=timing,
                               seed=seed, digest=result["digest"], expected_digest=expected,
                               victim_exitcode=result["victim_exitcode"],
                               fault_free_transfer_bytes=free["state_transfer_bytes"],
                               **{key: result[key] for key in METRICS if key != "consistent"},
                               consistent=int(ok))
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    if not ok:
                        raise RuntimeError(f"fault run failed: {row}")
                    groups[size, policy, stage, timing].append(row)
    summary = []
    for (size, policy, stage, timing), rows in groups.items():
        rec = dict(size=size, policy=policy, stage=stage, timing=timing, n=len(rows),
                   fault_free_transfer_bytes=rows[0]["fault_free_transfer_bytes"])
        for key in METRICS:
            values = [r[key] for r in rows]
            rec[key + "_mean"] = mean(values)
            rec[key + "_std"] = stdev(values)
        summary.append(rec)
    write_csv("defense_fault_summary.csv", summary)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, size in zip(axes, SIZES):
        for policy in STRATS:
            rows = [r for r in summary if r["size"] == size and r["policy"] == policy and r["stage"] == 1]
            ax.errorbar(range(3), [r["recovery_time_s_mean"] for r in rows],
                        yerr=[r["recovery_time_s_std"] for r in rows], marker="o", label=policy)
        ax.set_xticks(range(3), ["during", "pre-confirm", "post-confirm"], rotation=15)
        ax.set_title(f"Workload {size}")
    axes[0].set_ylabel("Recovery time (s)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(FIGS / "defense_fault_windows.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
