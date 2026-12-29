"""Case study: Microsoft 365 gateway outage (Nov 12-14, 2026) reconstructed in FIVES.

Public reporting (Microsoft post-incident statements, press coverage):
  * A latent bug (introduced Jul 2026) in a Windows component on networking gateway
    servers stayed dormant on older hardware and fired on newer multi-core servers
    under load.
  * ~14% of gateway capacity was already offline for an unrelated reason.
  * A routine Teams traffic switch added load to the gateways.
  * Gateways hit by the bug failed health checks and were evicted automatically.
    Their traffic moved to the survivors, which then tripped too ("self-DDoS").
    More than 80% of gateways became unresponsive. Exchange Online was down ~24h.

This harness models the gateway fleet as an equivalent system and asks two questions:
  (1) Can FIVES localize the faulty gateway cohort during the gray-failure window?
  (2) Do the diagnostic actions of each strategy (FIVES vs. baselines vs. the
      status-quo health-check eviction) push surviving cohorts past their trip point?

Everything below the FIVES engine (topology, utilization numbers, trip points, the
cascade model, the load-aware guard) is a case-study assumption, not Microsoft data.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from fives import (  # noqa: E402
    ActiveProbe,
    CheapestFirstOperatorPlanner,
    ComponentReset,
    FailureMode,
    FailureSpec,
    FivesPlanner,
    MultiOutcomeEfficacyEstimator,
    MultiRoundBayesianPGM,
    NetPilotPlanner,
    NetworkSystem,
    PacketMirror,
    Perturbation,
    SafetyConfig,
    SafetyFilter,
    SetIntersectionInference,
    TwoPhaseImpactEstimator,
    run_episode,
)

# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
INGRESS = 0
LBS = (1, 2)                       # Front-door / L4 load balancers
PLANNED_COHORTS = 14               # Planned gateway cohorts
OLD_SKU = tuple(range(3, 11))      # 8 cohorts on older hardware
NEW_SKU = tuple(range(11, 15))     # 4 cohorts on newer multi-core hardware
GWS = OLD_SKU + NEW_SKU            # 12 live cohorts -> 2/14 = 14.3% offline
EXO_FE = 15                        # Exchange Online front-end tier
TEAMS_MT = 16                      # Teams middle tier
EXO_SINK = 17                      # Outlook/Exchange clients (measurement endpoint)
TEAMS_SINK = 18                    # Teams clients (measurement endpoint)
ENDPOINTS = {INGRESS, EXO_SINK, TEAMS_SINK}
PAIRS = ((INGRESS, EXO_SINK), (INGRESS, TEAMS_SINK))
MIDDLE = tuple(sorted(set(LBS) | set(GWS) | {EXO_FE, TEAMS_MT}))

LABELS: Dict[int, str] = {INGRESS: "client-ingress", 1: "frontdoor-lb-1", 2: "frontdoor-lb-2",
                          EXO_FE: "exo-frontend", TEAMS_MT: "teams-mt",
                          EXO_SINK: "outlook-clients", TEAMS_SINK: "teams-clients"}
for i, g in enumerate(OLD_SKU):
    LABELS[g] = f"gw-gen1-{i + 1:02d}"
for i, g in enumerate(NEW_SKU):
    LABELS[g] = f"gw-gen2mc-{i + 1:02d}"


@dataclass(frozen=True)
class FleetParams:
    gw_util: float                 # Utilization of each live gateway cohort when the fault fires
    lb_util: float = 0.50
    backend_util: float = 0.55
    gen1_trip: float = 0.92        # Utilization at which an old-SKU cohort fails health checks
    gen2_trip: float = 0.82        # Latent-bug trip point on the new multi-core SKU (assumption)
    infra_trip: float = 0.92       # LBs / backends
    headroom_guard: float = 0.80   # Generic SRE headroom policy used by the load-aware guard
    timeout_rate: float = 0.08     # Fraction of requests through the faulty cohort that time out


def node_util(params: FleetParams, n: int) -> float:
    if n in GWS:
        return params.gw_util
    if n in LBS:
        return params.lb_util
    assert n in (EXO_FE, TEAMS_MT), n
    return params.backend_util


def node_trip(params: FleetParams, n: int) -> float:
    if n in NEW_SKU:
        return params.gen2_trip
    if n in OLD_SKU:
        return params.gen1_trip
    return params.infra_trip


def build_system(params: FleetParams) -> NetworkSystem:
    g = nx.Graph()
    for lb in LBS:
        g.add_edge(INGRESS, lb)
        for gw in GWS:
            g.add_edge(lb, gw)
    for gw in GWS:
        g.add_edge(gw, EXO_FE)
        g.add_edge(gw, TEAMS_MT)
    g.add_edge(EXO_FE, EXO_SINK)
    g.add_edge(TEAMS_MT, TEAMS_SINK)

    caps: Dict[Tuple[int, int], float] = {}
    loads: Dict[Tuple[int, int], float] = {}
    for u, v in g.edges():
        inner = [n for n in (u, v) if n not in ENDPOINTS]
        ld = max(node_util(params, n) for n in inner)
        for e in ((u, v), (v, u)):
            caps[e] = 100.0
            loads[e] = ld

    safety = SafetyConfig(
        min_bandwidth_ratio=0.50,
        drain_banned_nodes=frozenset(),
        reset_banned_nodes=frozenset(ENDPOINTS | {EXO_FE, TEAMS_MT}),
        probe_banned_nodes=frozenset(ENDPOINTS),
        mirror_filtered_nodes=frozenset(),
        mirror_unfiltered_only_nodes=frozenset(),
        mirror_banned_nodes=frozenset(g.nodes()),
        external_blackbox_nodes=frozenset(ENDPOINTS),
        enable_subtle_weight_shifts=True,
        enable_group_splits=True,
        enable_packet_mirror=False,
        enable_component_reset=True,
    )
    return NetworkSystem(
        name="M365-Gateway",
        graph=g,
        switch_nodes=sorted(g.nodes()),
        rack_nodes=sorted(ENDPOINTS),
        node_names=LABELS,
        edge_capacities=caps,
        edge_loads=loads,
        safety=safety,
        dlb_routing=False,
    )


# ---------------------------------------------------------------------------
# Load redistribution + health-check cascade model (case-study specific)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CascadeResult:
    first_round_peak_util: float        # Peak utilization on any healthy node right after the action
    first_round_peak_node: int
    tripped: Tuple[int, ...]             # Healthy nodes that failed health checks (transitively)
    tripped_gw_frac: float               # Fraction of live gateway cohorts tripped (incl. removed)
    pairs_blackholed: Tuple[Tuple[int, int], ...]


def _weighted_paths(system: NetworkSystem, pair: Tuple[int, int], pert: Optional[Perturbation],
                    removed: Set[int]) -> List[Tuple[Tuple[int, ...], float]]:
    if pert is None or isinstance(pert, (ComponentReset, ActiveProbe, PacketMirror)):
        pw = system.paths_under_perturbation(pair, None)
    else:
        pw = system.paths_under_perturbation(pair, pert)
    kept = [(p, w) for p, w in pw if not any(n in removed for n in p)]
    tot = sum(w for _, w in kept)
    if tot <= 0.0:
        return []
    return [(p, w / tot) for p, w in kept]


def _node_shares(system: NetworkSystem, pert: Optional[Perturbation],
                 removed: Set[int]) -> Tuple[Dict[int, float], List[Tuple[int, int]]]:
    shares = {n: 0.0 for n in MIDDLE}
    dead: List[Tuple[int, int]] = []
    for pair in PAIRS:
        pw = _weighted_paths(system, pair, pert, removed)
        if len(pw) == 0:
            dead.append(pair)
            continue
        for p, w in pw:
            for n in p:
                if n in shares:
                    shares[n] += w
    return shares, dead


def evaluate_cascade(system: NetworkSystem, params: FleetParams, pert: Optional[Perturbation],
                     pre_removed: Set[int], culprit: Optional[int]) -> CascadeResult:
    """Apply `pert` (and remove `pre_removed`), redistribute load, iterate health-check trips."""
    base_shares, _ = _node_shares(system, None, set())
    removed = set(pre_removed)
    if isinstance(pert, ComponentReset):
        removed.add(pert.node)

    tripped: List[int] = []
    first_peak, first_node = 0.0, -1
    dead: List[Tuple[int, int]] = []
    rnd = 0
    while True:
        shares, dead = _node_shares(system, pert, removed)
        utils = {n: node_util(params, n) * shares[n] / base_shares[n] for n in MIDDLE if n not in removed}
        healthy = {n: u for n, u in utils.items() if n != culprit}
        if rnd == 0 and len(healthy) > 0:
            first_node = max(healthy, key=lambda n: healthy[n])
            first_peak = healthy[first_node]
        new_trips = [n for n, u in healthy.items() if u > node_trip(params, n)]
        if len(new_trips) == 0:
            break
        tripped.extend(sorted(new_trips))
        removed.update(new_trips)
        rnd += 1

    gw_down = sum(1 for g in GWS if g in removed)
    return CascadeResult(
        first_round_peak_util=first_peak,
        first_round_peak_node=first_node,
        tripped=tuple(tripped),
        tripped_gw_frac=gw_down / float(len(GWS)),
        pairs_blackholed=tuple(dead),
    )


class LoadAwareSafetyFilter(SafetyFilter):
    """FIVES SafetyFilter + generic headroom rule: reject actions predicted to push any node above guard.

    Uses only per-node utilization telemetry and the routing model; it does NOT know the culprit or
    the latent-bug trip point.
    """

    def __init__(self, system: NetworkSystem, params: FleetParams):
        super().__init__(system)
        self.params = params
        self._cache: Dict[Tuple, bool] = {}

    def is_safe(self, p: Perturbation, active_pairs: Sequence[Tuple[int, int]]) -> bool:
        if not super().is_safe(p, active_pairs):
            return False
        if p.key not in self._cache:
            res = evaluate_cascade(self.system, self.params, p, set(), culprit=None)
            self._cache[p.key] = res.first_round_peak_util <= self.params.headroom_guard
        return self._cache[p.key]


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def action_label(p: Optional[Perturbation]) -> str:
    if p is None:
        return "passive"
    return type(p).__name__


def describe(p: Perturbation) -> str:
    k = p.key
    def nm(n):  # noqa: E306
        return LABELS[n]
    kind = k[0]
    if kind == "active_probe":
        return f"ActiveProbe {nm(k[1])} -> {nm(k[2])}"
    if kind == "subtle_weight_shift":
        return f"SubtleWeightShift {nm(k[1])}->{nm(k[2])} x{k[3]} (pair {nm(k[4][1])})"
    if kind == "flow_link_drain":
        return f"FlowLinkDrain {nm(k[1])}->{nm(k[2])} (pair {nm(k[3][1])})"
    if kind == "flow_group_split":
        return f"FlowGroupSplit at {nm(k[1])} drain {[nm(x) for x in k[2]]} (pair {nm(k[3][1])})"
    if kind == "full_link_drain":
        return f"FullLinkDrain {nm(k[1])}-{nm(k[2])}"
    if kind == "component_reset":
        return f"ComponentReset {nm(k[1])}"
    raise ValueError(k)


def run_strategy(label: str, system: NetworkSystem, params: FleetParams, culprit: int, seed: int) -> Dict:
    spec = FailureSpec(
        FailureMode.HIGH_LATENCY,
        culprit,
        PAIRS,
        drop_prob=params.timeout_rate,
        latency_inflation_us=1000.0,
        latency_jitter_us=10.0,
        latency_threshold_us=37.19,
    )
    imp = TwoPhaseImpactEstimator(system)
    eff = MultiOutcomeEfficacyEstimator(system)
    plain = SafetyFilter(system)
    guarded = LoadAwareSafetyFilter(system, params)
    if label == "FIVES (load-aware guard)":
        planner = FivesPlanner(system, guarded, imp, eff, tradeoff_lambda=0.7)
        inf = MultiRoundBayesianPGM(system, path_aware=False, excluded_endpoints=set(ENDPOINTS))
    elif label == "FIVES (no load guard)":
        planner = FivesPlanner(system, plain, imp, eff, tradeoff_lambda=0.7)
        inf = MultiRoundBayesianPGM(system, path_aware=False, excluded_endpoints=set(ENDPOINTS))
    elif label == "Operator (cheapest-first)":
        planner = CheapestFirstOperatorPlanner(system, plain, imp, eff, np.random.default_rng(seed + 1))
        inf = SetIntersectionInference(system, path_aware=False)
    elif label == "NetPilot (mitigation search)":
        planner = NetPilotPlanner(system, plain, imp)
        inf = SetIntersectionInference(system, path_aware=False)
    else:
        raise ValueError(label)

    res = run_episode(system, spec, planner, inf, imp, np.random.default_rng(seed),
                      max_steps=30, candidate_pool=list(MIDDLE))

    steps = []
    worst: Optional[CascadeResult] = None
    for st in res.trajectory[1:]:
        cr = evaluate_cascade(system, params, st.perturbation, set(), culprit)
        steps.append({
            "step": st.step_idx,
            "action": describe(st.perturbation),
            "type": action_label(st.perturbation),
            "time_s": round(st.impact.total_time_sec, 2),
            "disruption": round(st.impact.total_disruption, 4),
            "suspects": len(st.eq_set),
            "peak_util": round(cr.first_round_peak_util, 4),
            "tripped": [LABELS[n] for n in cr.tripped],
            "gw_down_frac": round(cr.tripped_gw_frac, 4),
        })
        if worst is None or cr.tripped_gw_frac > worst.tripped_gw_frac or (
                cr.tripped_gw_frac == worst.tripped_gw_frac
                and cr.first_round_peak_util > worst.first_round_peak_util):
            worst = cr

    cascaded = worst is not None and len(worst.tripped) > 0
    return {
        "strategy": label,
        "culprit": LABELS[culprit],
        "initial_suspects": res.initial_eq_size,
        "final_suspects": [LABELS[n] for n in res.final_eq_set],
        "num_actions": res.num_perturbations,
        "ttl_sec": res.total_ttl_sec,
        "disruption": res.total_disruption,
        "precision": res.precision,
        "recall": res.recall,
        "max_peak_util": worst.first_round_peak_util if worst is not None else 0.0,
        "cascade": cascaded,
        "worst_gw_down_frac": worst.tripped_gw_frac if worst is not None else 0.0,
        "action_types": sorted({s["type"] for s in steps}),
        "steps": steps,
    }


def status_quo(system: NetworkSystem, params: FleetParams, culprit: int) -> Dict:
    """What happened: the faulty cohort fails health checks and is evicted from rotation."""
    cr = evaluate_cascade(system, params, None, {culprit}, culprit)
    return {
        "strategy": "Status quo (health-check eviction)",
        "culprit": LABELS[culprit],
        "max_peak_util": cr.first_round_peak_util,
        "cascade": len(cr.tripped) > 0,
        "worst_gw_down_frac": cr.tripped_gw_frac,
        "tripped": [LABELS[n] for n in cr.tripped],
        "pairs_blackholed": [LABELS[p[1]] for p in cr.pairs_blackholed],
    }


def safe_eviction_capacity(params: FleetParams) -> int:
    """Smallest number of extra gateway cohorts needed so evicting one cohort stays under the guard."""
    live = len(GWS)
    demand = params.gw_util * live
    extra = 0
    while demand / float(live + extra - 1) > params.headroom_guard:
        extra += 1
    return extra


STRATEGIES = ("FIVES (load-aware guard)", "FIVES (no load guard)",
              "Operator (cheapest-first)", "NetPilot (mitigation search)")


def summarize(rows: List[Dict]) -> Dict:
    def m(key):  # noqa: E306
        return float(np.mean([r[key] for r in rows]))
    return {
        "trials": len(rows),
        "mean_actions": m("num_actions"),
        "mean_ttl_sec": m("ttl_sec"),
        "mean_disruption": m("disruption"),
        "mean_precision": m("precision"),
        "recall": m("recall"),
        "cascade_rate": float(np.mean([1.0 if r["cascade"] else 0.0 for r in rows])),
        "mean_worst_gw_down_frac": m("worst_gw_down_frac"),
        "mean_max_peak_util": m("max_peak_util"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--headline_util", type=float, default=0.76)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Headline scenario derivation (assumption): planned util 0.62 on 14 cohorts; 2 offline -> 0.62*14/12
    # = 0.723; Teams traffic switch adds ~5% -> ~0.76.
    sweep = [0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78]
    if args.headline_util not in sweep:
        sweep.append(args.headline_util)
        sweep.sort()

    results = {"sweep": {}, "headline_util": args.headline_util, "params": None, "headline_trace": None}
    for u in sweep:
        params = FleetParams(gw_util=u)
        system = build_system(params)
        per: Dict[str, List[Dict]] = {s: [] for s in STRATEGIES}
        sq: List[Dict] = []
        for culprit in NEW_SKU:
            sq.append(status_quo(system, params, culprit))
            for rep in range(args.reps):
                seed = 7000 + culprit * 100 + rep
                for s in STRATEGIES:
                    per[s].append(run_strategy(s, system, params, culprit, seed))
        entry = {s: summarize(per[s]) for s in STRATEGIES}
        entry["Status quo (health-check eviction)"] = {
            "cascade_rate": float(np.mean([1.0 if r["cascade"] else 0.0 for r in sq])),
            "mean_worst_gw_down_frac": float(np.mean([r["worst_gw_down_frac"] for r in sq])),
            "mean_max_peak_util": float(np.mean([r["max_peak_util"] for r in sq])),
            "example": sq[0],
        }
        entry["extra_cohorts_for_safe_eviction"] = safe_eviction_capacity(params)
        results["sweep"][f"{u:.2f}"] = entry
        if abs(u - args.headline_util) < 1e-9:
            results["params"] = asdict(params)
            results["headline_trace"] = {s: per[s][0] for s in STRATEGIES}
            results["headline_trace"]["Status quo (health-check eviction)"] = sq[0]
            results["headline_all"] = {s: per[s] for s in STRATEGIES}
        print(f"util={u:.2f} " + " | ".join(
            f"{s.split(' (')[0][:8]}:{entry[s]['mean_actions']:.1f}a/{entry[s]['mean_ttl_sec']:.0f}s/"
            f"P{entry[s]['mean_precision']:.2f}/casc{entry[s]['cascade_rate']:.2f}"
            for s in STRATEGIES) + f" | SQ casc {entry['Status quo (health-check eviction)']['cascade_rate']:.2f}",
            flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
