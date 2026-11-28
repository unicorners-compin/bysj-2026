"""Cross load and far-link capacity, with paired seeds and independent tuning."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from statistics import mean, stdev

from .experiment import (Cond, FIGS, NetCfg, ORDER, POLICIES, SEEDS, clean,
                         plt, simulate, summarize, tune_theta, write_csv)

LOADS = (0.3, 0.5, 0.65)
BANDWIDTHS = (200, 500, 1000)


def run_cell(args):
    load, bw, name, seed, theta = args
    cfg = NetCfg()
    cond = Cond("grid", load, 1000, bw)
    pol = POLICIES["joint_migrate"] if name == "zero_threshold" else POLICIES[name]
    if pol.migrate:
        pol = replace(pol, theta_ms=0 if name == "zero_threshold" else theta)
    metrics = simulate(cond, cfg, pol, seed)
    return dict(rho=load, far_bw_mbps=bw, policy=name, seed=seed, tasks=cfg.n_tasks,
                theta_ms=pol.theta_ms, **clean(metrics)), metrics["_node_util"]


def main():
    FIGS.mkdir(exist_ok=True)
    theta, tuning = tune_theta(NetCfg())
    write_csv("grid_tuning.csv", tuning)
    cells = product(LOADS, BANDWIDTHS, (*ORDER, "zero_threshold"), SEEDS, (theta,))
    with ProcessPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(run_cell, cells, chunksize=3))
    rows = [row for row, _ in samples]
    nodes = []
    for row, util in samples:
        for node, fraction in enumerate(util):
            nodes.append(dict(rho=row["rho"], far_bw_mbps=row["far_bw_mbps"], policy=row["policy"],
                              seed=row["seed"], node=node, busy_fraction=float(fraction)))
    write_csv("grid_node_load.csv", nodes)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for policy in ("least_load", "joint", "joint_migrate"):
        groups = [[r["busy_fraction"] for r in nodes if r["rho"] == 0.65 and r["far_bw_mbps"] == 200
                   and r["policy"] == policy and r["node"] == node] for node in range(8)]
        ax.errorbar(range(8), [mean(g) for g in groups], yerr=[stdev(g) for g in groups],
                    marker="o", label=policy)
    ax.set(xlabel="Node (0-5 near, 6-7 far)", ylabel="Busy time / simulation duration",
           title="High load, far links at 200 Mbit/s")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "grid_node_load.png", dpi=150)
    plt.close(fig)
    write_csv("grid_runs.csv", rows)
    summary = summarize(rows, ["rho", "far_bw_mbps", "policy"])
    write_csv("grid_summary.csv", summary)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, load in zip(axes, LOADS):
        for name in ("joint_migrate", "zero_threshold"):
            group = [r for r in summary if r["rho"] == load and r["policy"] == name]
            ax.errorbar(BANDWIDTHS, [r["migration_count_mean"] for r in group],
                        yerr=[r["migration_count_std"] for r in group], marker="o", label=name)
        ax.set(xlabel="Far-link bandwidth (Mbit/s)", title=f"Load = {load}")
    axes[0].set_ylabel("Migrated tasks per 10,000 arrivals")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(FIGS / "grid_migration_count.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
