"""Rebuild the defense figures from source in a fresh output directory."""
import argparse
import csv
import os
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODULES = {"01": ("thesis", "experiment"),
           "02": ("thesis", "experiment", "mp_experiment", "defense"),
           "03": ("thesis", "experiment", "defense")}


def verify(topic, folder):
    if topic == "01":
        tests = [("regime_budget_per_seed.csv", ("regime", "budget_level", "policy", "seed"),
                  product(("stable", "moderate", "dynamic"), ("tight", "mid", "loose"),
                          ("full", "fixed", "latency_aware"), range(3)))]
        required = ["thesis/accuracy_latency.png", "thesis/model_accuracy.csv",
                    "thesis/main_results_summary.csv", "thesis/tradeoff_mid_budget.csv",
                    "thesis/k3_relay_results.csv", "thesis/dynamic_network_results.csv"]
        if len(list((folder / "thesis").glob("fig*.png"))) != 7:
            raise RuntimeError("expected seven numbered thesis figures")
    elif topic == "02":
        tests = [("defense_fault_runs.csv", ("size", "policy", "stage", "timing", "seed"),
                  product("ABC", ("per_stage", "recompute", "selective"), range(3),
                          ("during", "before_confirm", "after_confirm"), range(5)))]
        required = ["defense_fault_summary.csv", "defense_fault_windows.png", "mp_summary.csv"]
    else:
        tests = [("grid_runs.csv", ("rho", "far_bw_mbps", "policy", "seed"),
                  product((0.3, 0.5, 0.65), (200, 500, 1000),
                          ("random", "round_robin", "nearest", "least_load", "comm_only",
                           "load_only", "joint", "joint_migrate", "zero_threshold"), range(1, 6)))]
        required = ["grid_summary.csv", "grid_migration_count.png", "grid_node_load.csv", "grid_node_load.png", "theta_sweep.csv"]
    for filename, keys, cells in tests:
        with (folder / filename).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        actual = {tuple(r[k] for k in keys) for r in rows}
        expected = {tuple(map(str, cell)) for cell in cells}
        if actual != expected or len(rows) != len(expected):
            raise RuntimeError(f"unexpected experiment coverage in {filename}")
        if topic == "02" and any(r["consistent"] != "1" or r["digest"] != r["expected_digest"] for r in rows):
            raise RuntimeError("recovered result differs from reference")
    for name in required:
        if (folder / name).stat().st_size == 0:
            raise RuntimeError(f"empty output: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", choices=MODULES, nargs="+", default=list(MODULES))
    parser.add_argument("--out", type=Path, default=Path("defense-results"))
    parser.add_argument("--train", action="store_true", help="download MNIST and retrain topic 01 (requires torch)")
    args = parser.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUTF8="1")
    for topic in args.topic:
        original = next(ROOT.glob(topic + "-*"))
        work = args.out.resolve() / original.name
        work.mkdir(parents=True, exist_ok=False)
        shutil.copytree(original / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
        figs = work / "figs"
        figs.mkdir()
        modules = list(MODULES[topic])
        if topic == "01":
            if args.train:
                modules.insert(0, "train")
            else:
                for name in ["compute_timing.csv", "train_log.csv", "model_summary.csv", "env.txt", *(f"exit_outputs_seed{s}.npz" for s in range(3))]:
                    shutil.copy2(original / "figs" / name, figs / name)
        for module in modules:
            print(f"[{topic}] src.{module}", flush=True)
            subprocess.run([sys.executable, "-m", f"src.{module}"], cwd=work, env=env, check=True)
        subprocess.run([sys.executable, str(ROOT / "paper_tables.py"), topic, str(work)], env=env, check=True)
        verify(topic, figs)
        print(f"[{topic}] verified: {figs}", flush=True)


if __name__ == "__main__":
    main()
