"""Command-line entry point for FIVES (`python -m fives` or `fives`)."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapters import DoubleO7Adapter, NetBouncerAdapter, ScoreAdapter, SetReduceAdapter
from .evaluators import MultiOutcomeEfficacyEstimator, SafetyFilter, TwoPhaseImpactEstimator
from .experiments import BUILTIN_TOPOLOGIES, TOPO_DIR, PairSplitPlanner
from .inference import MultiRoundBayesianPGM, SetIntersectionInference
from .planners import CheapestFirstOperatorPlanner, ExactOptimalPlanner, RandomSafePlanner
from .runner import run_episode
from .systems import FailureMode, FailureSpec, NetworkSystem, SafetyConfig, load_campus_prod_system, load_edgelist_network

MENU_TOKENS = frozenset({
    "probe",
    "mirror",
    "acl",
    "drain",
    "full_drain",
    "weight",
    "split",
    "static_route",
    "ospf",
    "switch_disable",
    "reset",
})

MENU_PRESETS: Dict[str, frozenset[str]] = {
    "standard": frozenset({"probe", "drain", "reset"}),
    "all": MENU_TOKENS,
}

MODE_DEFAULTS: Dict[str, Dict] = {
    "blackhole": {"mode": FailureMode.BLACKHOLE, "drop_prob": 1.0, "bg_noise_prob": 1.0e-6},
    "silent_drop": {"mode": FailureMode.SILENT_DROP, "drop_prob": 0.03, "bg_noise_prob": 1.0e-4},
    "high_latency": {
        "mode": FailureMode.HIGH_LATENCY,
        "drop_prob": 0.25,
        "latency_inflation_us": 50.0,
        "latency_jitter_us": 10.0,
        "latency_threshold_us": 37.19,
    },
    "intermittent": {"mode": FailureMode.INTERMITTENT, "drop_prob": 0.08, "duty_cycle": 0.55},
}


def _resolve_topology(spec: str) -> Tuple[str, str]:
    if spec in BUILTIN_TOPOLOGIES:
        return spec, os.path.join(TOPO_DIR, BUILTIN_TOPOLOGIES[spec])
    if os.path.isfile(spec):
        return os.path.splitext(os.path.basename(spec))[0], spec
    names = ", ".join(sorted(BUILTIN_TOPOLOGIES))
    raise FileNotFoundError(f"Topology {spec!r} not found. Use a file path or one of: {names}")


def _parse_menu(menu_spec: str) -> frozenset[str]:
    key = menu_spec.strip().lower()
    if key in MENU_PRESETS:
        return MENU_PRESETS[key]
    tokens = frozenset(tok.strip() for tok in key.split(",") if tok.strip())
    if not tokens:
        raise ValueError("Empty --menu specification")
    unknown = sorted(tokens - MENU_TOKENS)
    if unknown:
        valid = ", ".join(sorted(MENU_PRESETS) + sorted(MENU_TOKENS))
        raise ValueError(f"Unknown menu token(s): {unknown}. Valid values: {valid}")
    return tokens


def _safety_for_menu(all_switches: frozenset[int], menu: frozenset[str], mirror_subsets: bool = False) -> SafetyConfig:
    has_drain = "drain" in menu
    has_full_drain = "full_drain" in menu
    return SafetyConfig(
        probe_banned_nodes=frozenset() if "probe" in menu else all_switches,
        drain_banned_nodes=frozenset() if (has_drain or has_full_drain) else all_switches,
        enable_flow_link_drains=has_drain,
        enable_subtle_weight_shifts="weight" in menu,
        enable_group_splits="split" in menu,
        enable_packet_mirror="mirror" in menu,
        mirror_filtered_nodes=all_switches if "mirror" in menu else frozenset(),
        mirror_subsets=mirror_subsets,
        acl_counter_nodes=all_switches if "acl" in menu else frozenset(),
        enable_static_routes="static_route" in menu,
        enable_ospf_weights="ospf" in menu,
        enable_switch_disable="switch_disable" in menu,
        enable_component_reset="reset" in menu,
    )


def _resolve_node(net: NetworkSystem, token: str) -> int:
    text = token.strip()
    if text.isdigit():
        node = int(text)
        if node not in net.G:
            raise ValueError(f"Node {node} is not in topology {net.name}")
        return node
    matches = [nid for nid, name in net.node_names.items() if name == text]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Node {token!r} is not in topology {net.name}")


def _node_label(net: NetworkSystem, node: int) -> str:
    if node in net.node_names:
        name = net.node_names[node]
        return f"{name}({node})" if name != str(node) else str(node)
    return str(node)


def _pick_pair_for_fault(net: NetworkSystem, fault: int, seed: int) -> Tuple[int, int]:
    racks = list(net.rack_nodes) if net.rack_nodes else sorted(net.switch_nodes)
    candidates: List[Tuple[int, int]] = []
    for i, src in enumerate(racks):
        for dst in racks[i + 1 :]:
            paths = net.shortest_paths(src, dst)
            if any(fault in path[1:-1] for path in paths):
                candidates.append((int(src), int(dst)))
    if not candidates:
        for i, src in enumerate(racks):
            for dst in racks[i + 1 :]:
                if any(fault in path for path in net.shortest_paths(src, dst)):
                    candidates.append((int(src), int(dst)))
    if not candidates:
        raise ValueError(f"No shortest path between racks traverses node {fault} in {net.name}")
    rng = np.random.default_rng(seed)
    return candidates[int(rng.integers(len(candidates)))]


def _parse_pair(net: NetworkSystem, raw: str) -> Tuple[int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected --pair SRC,DST, got {raw!r}")
    return (_resolve_node(net, parts[0]), _resolve_node(net, parts[1]))


def cmd_localize(args: argparse.Namespace) -> int:
    name, path = _resolve_topology(args.topology)
    menu = _parse_menu(args.menu)
    if name == "campus-str":
        net = load_campus_prod_system(path)
    else:
        net = load_edgelist_network(path, name=name)
    net.safety = _safety_for_menu(frozenset(net.switch_nodes), menu, args.max_cost is not None)

    fault = _resolve_node(net, args.fault)
    if args.pair:
        pairs = tuple(_parse_pair(net, raw) for raw in args.pair)
    else:
        pairs = (_pick_pair_for_fault(net, fault, args.seed),)

    params = dict(MODE_DEFAULTS[args.mode])
    if args.drop_prob is not None:
        params["drop_prob"] = args.drop_prob
    spec = FailureSpec(faulty_node=fault, affected_pairs=pairs, **params)
    bg = spec.unit_bad_prob(False)

    impact = TwoPhaseImpactEstimator(net)
    eff = MultiOutcomeEfficacyEstimator(net)

    lam = args.tradeoff_lambda
    safety = SafetyFilter(net, max_cost=args.max_cost, impact=impact, tradeoff_lambda=lam)
    if args.sequencer == "fives":
        planner = PairSplitPlanner(net, safety, impact, eff, tradeoff_lambda=lam)
    elif args.sequencer == "netpilot":
        planner = CheapestFirstOperatorPlanner(net, safety, impact, eff, np.random.default_rng(args.seed + 1), tradeoff_lambda=lam)
    elif args.sequencer == "smartop":
        planner = RandomSafePlanner(net, safety, np.random.default_rng(args.seed + 1))
    else:
        planner = ExactOptimalPlanner(net, safety, impact, eff, tradeoff_lambda=lam)

    if args.inference == "bayesian":
        inf = MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=bg)
    elif args.inference == "set-reduce":
        inf = SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg)
    elif args.inference == "netbouncer":
        inf = NetBouncerAdapter(net, path_aware=False, bg_noise_prob=bg)
    elif args.inference == "007":
        inf = DoubleO7Adapter(net, path_aware=False, bg_noise_prob=bg)
    elif args.inference == "score":
        inf = ScoreAdapter(net, path_aware=False, bg_noise_prob=bg)
    else:
        inf = SetReduceAdapter(net, path_aware=False, bg_noise_prob=bg)

    res = run_episode(net, spec, planner, inf, impact, np.random.default_rng(args.seed), max_steps=args.max_steps)

    pair_str = ", ".join(f"{_node_label(net, s)}->{_node_label(net, d)}" for s, d in pairs)
    print(f"Topology: {net.name} | Fault: {_node_label(net, fault)} ({args.mode}) | Pairs: {pair_str}")
    print(f"Sequencer: {planner.name} | Inference: {args.inference} | Menu: {','.join(sorted(menu))} | lambda={lam}")
    print()
    print(f"{'Round':>5}  {'Perturbation':<38}  {'Cost':>7}  {'Suspects':>8}")
    print(f"{'-'*5}  {'-'*38}  {'-'*7}  {'-'*8}")
    total_cost = 0.0
    for st in res.trajectory:
        if st.perturbation is None:
            print(f"{st.step_idx:>5}  {'(initial telemetry)':<38}  {0.0:>7.2f}  {len(st.eq_set):>8}")
        else:
            step_cost = st.impact.scalar_cost(lam)
            total_cost += step_cost
            print(f"{st.step_idx:>5}  {st.perturbation.short_name():<38}  {step_cost:>7.2f}  {len(st.eq_set):>8}")
    print()
    final_labels = ", ".join(_node_label(net, n) for n in res.final_eq_set)
    print(
        f"Result: [{final_labels}] | perturbations={res.num_perturbations} | "
        f"cost={total_cost:.2f} | time={res.total_ttl_sec:.1f}s | "
        f"precision={res.precision:.2f} | recall={res.recall:.2f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fives", description="FIVES: Fault Inference via Equivalence Separation")
    sub = parser.add_subparsers(dest="command", required=True)

    loc = sub.add_parser("localize", help="Run one active fault localization episode and print each round")
    loc.add_argument("--topology", required=True, help="Built-in name (e.g. B4, Clos-K10, campus) or path to .edgelist")
    loc.add_argument("--fault", required=True, help="Faulty node ID (or switch name for named topologies)")
    loc.add_argument("--pair", action="append", default=[], help="Affected SRC,DST pair (repeatable; auto-picked if omitted)")
    loc.add_argument("--mode", choices=sorted(MODE_DEFAULTS), default="blackhole", help="Failure mode (default: blackhole)")
    loc.add_argument("--drop-prob", type=float, default=None, help="Override fault drop/trigger probability")
    loc.add_argument("--menu", default="standard", help="Preset (standard, all) or comma-separated tokens (probe,drain,reset,mirror,...)")
    loc.add_argument("--max-cost", type=float, default=None, help="Highest acceptable cost per perturbation; also lets FIVES mirror at several switches at once")
    loc.add_argument("--sequencer", choices=["fives", "netpilot", "smartop", "opt"], default="fives")
    loc.add_argument(
        "--inference",
        choices=["bayesian", "set-reduce", "netbouncer", "007", "score", "set-reduce-likelihood"],
        default="bayesian",
    )
    loc.add_argument("--lambda", dest="tradeoff_lambda", type=float, default=0.5, help="Disruption vs time weight in [0, 1]")
    loc.add_argument("--seed", type=int, default=0, help="Random seed")
    loc.add_argument("--max-steps", type=int, default=40, help="Maximum perturbation rounds")
    loc.set_defaults(func=cmd_localize)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
