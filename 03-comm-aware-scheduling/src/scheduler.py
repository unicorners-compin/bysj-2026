"""Communication-load-aware task placement (legacy static scoring demo).

NOTE: the alpha/beta naming here is the opposite of src/des.py. Here
alpha weights CPU load and beta weights communication load, while in
des.py Policy.alpha weights the communication term and Policy.beta
weights the queueing term. Kept only as a legacy对照 example; the
paper's main results use des.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Node:
    name: str
    cpu_load: float  # 0..1
    comm_load: float  # 0..1 outbound/inbound aggregate


@dataclass
class Placement:
    task: str
    node: str
    score: float


def score_node(node: Node, alpha: float = 0.4, beta: float = 0.6) -> float:
    """Lower is better. Emphasize communication load by default."""
    return alpha * node.cpu_load + beta * node.comm_load


def place_tasks(
    tasks: List[str],
    nodes: List[Node],
    alpha: float = 0.4,
    beta: float = 0.6,
    cpu_bump: float = 0.15,
    comm_bump: float = 0.2,
) -> List[Placement]:
    """Greedy: assign each task to the current best-scoring node, then bump load."""
    loads: Dict[str, Tuple[float, float]] = {
        n.name: (n.cpu_load, n.comm_load) for n in nodes
    }
    out: List[Placement] = []
    for task in tasks:
        best_name = None
        best_score = float("inf")
        for name, (cpu, comm) in loads.items():
            s = score_node(Node(name, cpu, comm), alpha=alpha, beta=beta)
            if s < best_score:
                best_score = s
                best_name = name
        assert best_name is not None
        out.append(Placement(task=task, node=best_name, score=best_score))
        cpu, comm = loads[best_name]
        # No 1.0 cap: with a cap, loads saturate after one or two tasks and
        # every node scores the same, so later placements carry no signal.
        loads[best_name] = (cpu + cpu_bump, comm + comm_bump)
    return out
