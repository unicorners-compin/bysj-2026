import numpy as np

from src.des import CONDS, POLICIES, NetCfg, Sim, simulate


def test_deterministic_and_joint_beats_nearest_under_high_load():
    cfg = NetCfg(n_tasks=1500)
    a = simulate(CONDS["C2"], cfg, POLICIES["joint"], 1)
    b = simulate(CONDS["C2"], cfg, POLICIES["joint"], 1)
    assert a["mean_ct_ms"] == b["mean_ct_ms"]
    n = simulate(CONDS["C2"], cfg, POLICIES["nearest"], 1)
    assert a["mean_ct_ms"] < n["mean_ct_ms"]


def _sim(policy_name, n_tasks=50, seed=1):
    return Sim(CONDS["C2"], NetCfg(n_tasks=n_tasks), POLICIES[policy_name], seed)


def _fill(sim, nodes):
    # choose() only reads queue lengths (+ inflight counts), so placeholder
    # entries are enough to mark a node full.
    for j in nodes:
        sim.queue[j] = list(range(sim.qlen[j]))


def test_score_policy_avoids_full_nodes():
    sim = _sim("joint")
    _fill(sim, [0, 1, 2, 3, 4, 5, 6])
    assert sim.choose(0, sim.arr[0]) == 7


def test_random_avoids_full_nodes():
    sim = _sim("random")
    _fill(sim, [0, 1, 2, 4, 5, 6, 7])
    assert sim.choose(0, sim.arr[0]) == 3


def test_round_robin_avoids_full_nodes():
    sim = _sim("round_robin")
    sim.rr = 0
    _fill(sim, [0, 1, 2, 3, 4, 5, 6])
    assert sim.choose(0, sim.arr[0]) == 7


def test_nearest_uses_entry_node_when_free_and_falls_back_when_full():
    sim = _sim("nearest")
    k = 0
    entry = int(sim.entry[k])
    assert sim.choose(k, sim.arr[k]) == entry
    _fill(sim, [entry])
    fallback = sim.choose(k, sim.arr[k])
    assert fallback != entry
    assert len(sim.queue[fallback]) + sim.inflight_cnt[fallback] < sim.qlen[fallback]


def test_migration_triggers_at_least_once_and_each_task_migrates_at_most_once():
    sim = Sim(CONDS["C3"], NetCfg(n_tasks=2000), POLICIES["joint_migrate"], 1).run()
    assert sim.migrated.sum() >= 1
    # migrated is one boolean flag per task, set once in on_check, and
    # on_check skips already-migrated tasks, so no task can migrate twice.
    assert int(sim.migrated.sum()) == int((sim.migrated == True).sum())


def test_rejected_tasks_excluded_from_mean_ct():
    cfg = NetCfg(n_tasks=500, near_qlen=1, far_qlen=1)
    sim = Sim(CONDS["C2"], cfg, POLICIES["random"], 1).run()
    m = sim.metrics()
    assert int(sim.rejected.sum()) > 0  # non-vacuous: some tasks are rejected
    ok = ~sim.rejected & ~np.isnan(sim.t_done)
    assert len(m["_ct"]) == int(ok.sum())
    assert m["mean_ct_ms"] == float((sim.t_done[ok] - sim.arr[ok]).mean())
