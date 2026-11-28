"""Latency-aware early-exit for a multi-stage pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


@dataclass
class StageResult:
    stage: int
    confidence: float
    latency_ms: float
    output: str


StageFn = Callable[[], Tuple[float, str, float]]  # confidence, output, cost_ms


def run_with_budget(
    stages: List[StageFn],
    budget_ms: float,
    confidence_threshold: float = 0.85,
) -> StageResult:
    """Run stages sequentially; exit early on confidence or remaining budget.

    The budget is a post-execution exit rule, not a pre-execution hard cap:
    a stage's cost is only known after it runs, so a stage whose cost alone
    exceeds the budget still executes and is returned. ``stages`` must not
    be empty.
    """
    if not stages:
        raise ValueError("at least one stage is required")
    elapsed = 0.0
    last: Optional[StageResult] = None
    for i, stage in enumerate(stages):
        # Peek cost by calling; stages are pure/demo and cheap.
        conf, out, cost = stage()
        if last is not None and elapsed + cost > budget_ms:
            return last
        elapsed += cost
        last = StageResult(stage=i + 1, confidence=conf, latency_ms=elapsed, output=out)
        if conf >= confidence_threshold or elapsed >= budget_ms:
            return last
    return last  # non-empty stages always set last


def demo_stages(seed: int = 0):
    """Deterministic toy stages for demos/tests.

    ``seed`` deterministically jitters confidence (+/-0.03) and cost (+/-1 ms)
    around the same base values, so different seeds give different stages
    while the demo behaviour (stage 1 under a 10 ms budget, stage 3 at
    confidence 0.85) is preserved.
    """
    import random

    rng = random.Random(seed)
    seq = [
        (0.55, "coarse", 8.0),
        (0.72, "mid", 12.0),
        (0.91, "fine", 20.0),
    ]
    out = []
    for conf, label, cost in seq:
        conf = round(min(0.99, max(0.01, conf + rng.uniform(-0.03, 0.03))), 3)
        cost = round(cost + rng.uniform(-1.0, 1.0), 3)
        def make(c=conf, lab=label, cst=cost):
            return lambda: (c, lab, cst)
        out.append(make())
    return out


def random_stages(rng, n_stages: int = 4):
    """Toy multi-stage pipeline: confidence rises, cost grows (simulated)."""
    import random
    assert isinstance(rng, random.Random)
    base_conf = rng.uniform(0.35, 0.55)
    stages = []
    for i in range(n_stages):
        conf = min(0.99, base_conf + i * rng.uniform(0.12, 0.22) + rng.uniform(-0.03, 0.03))
        cost = rng.uniform(5.0, 10.0) + i * rng.uniform(6.0, 12.0)
        label = f"stage{i+1}"
        def make(c=conf, lab=label, cst=cost):
            return lambda: (c, lab, cst)
        stages.append(make())
    return stages
