"""Simulation benchmark runners for FIVES paper evaluation.

All runners write compact summary JSON files consumed by `fives.reproduce`.
Testbed sweeps are excluded; run `testbed/run_all.sh` separately.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapters import DoubleO7Adapter, NetBouncerAdapter, ScoreAdapter, SetReduceAdapter
from .evaluators import ImpactBreakdown, MultiOutcomeEfficacyEstimator, SafetyFilter, TwoPhaseImpactEstimator
from .experiments import BUILTIN_TOPOLOGIES, TOPO_DIR, PairSplitPlanner, sample_valid_fault
from .inference import MultiRoundBayesianPGM, SetIntersectionInference
from .planners import CheapestFirstOperatorPlanner, ExactOptimalPlanner, Planner, RandomSafePlanner
from .runner import EpisodeResult, run_episode
from .systems import FailureMode, FailureSpec, NetworkSystem, SafetyConfig, load_edgelist_network

LAMBDA = 0.5
Z90 = 1.6448536269514722

MAIN_TOPOS = [
    "Clos-K10",
    "Clos-K14",
    "Clos-K20",
    "RRG-K10",
    "RRG-K14",
    "RRG-K20",
    "B4",
    "UsCarrier",
    "Kdl",
    "ASN2k",
]
EXTRA_TOPOS = ["Clos-K12", "Clos-K16", "Clos-K18", "RRG-K12", "RRG-K16", "RRG-K18"]
CLOS_TOPOS = ["Clos-K10", "Clos-K12", "Clos-K14", "Clos-K16", "Clos-K18", "Clos-K20"]
ADAPTER_TOPOS = ["Clos-K10", "Clos-K14", "RRG-K14", "B4", "UsCarrier"]
UNITCOST_INFERENCE_TOPOS = ["Clos-K20", "RRG-K20", "B4", "Kdl", "UsCarrier", "ASN2k", "campus"]
CAMPUS_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4]

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "blackhole": dict(mode=FailureMode.BLACKHOLE, drop_prob=1.0, bg_noise_prob=1.0e-6),
    "silent_drop": dict(mode=FailureMode.SILENT_DROP, drop_prob=0.03, bg_noise_prob=1.0e-4),
    "high_latency": dict(
        mode=FailureMode.HIGH_LATENCY,
        drop_prob=0.25,
        latency_inflation_us=50.0,
        latency_jitter_us=10.0,
        latency_threshold_us=37.19,
    ),
}
SCENARIO_SEED = {"blackhole": 1, "silent_drop": 2, "high_latency": 3}

# ML-cluster topology parameters (16 pods x 16 ToRs x 32 servers = 8,192 servers; 160 paths).
_ML_PODS, _ML_TORS, _ML_PLANES, _ML_CORES_PER_PLANE, _ML_SERVERS = 16, 16, 16, 10, 32
_ML_NUM_SWITCHES = _ML_PODS * _ML_TORS + _ML_PODS * _ML_PLANES + _ML_PLANES * _ML_CORES_PER_PLANE

_NET_CACHE: Dict[str, Tuple[NetworkSystem, SafetyFilter, TwoPhaseImpactEstimator, MultiOutcomeEfficacyEstimator]] = {}


def mean_ci90(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    assert len(arr) > 0
    m = float(np.mean(arr))
    ci = float(Z90 * np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": m, "ci90": ci}


def standard_safety(**kwargs: Any) -> SafetyConfig:
    return SafetyConfig(enable_subtle_weight_shifts=False, enable_group_splits=False, **kwargs)


def _topo_seed(name: str) -> int:
    return sum(ord(ch) * (i + 1) for i, ch in enumerate(name))


def _get_net(key: str, topo_path: str, **kwargs: Any):
    if key not in _NET_CACHE:
        net = load_edgelist_network(topo_path, name=key, **kwargs)
        _NET_CACHE[key] = (
            net,
            SafetyFilter(net),
            TwoPhaseImpactEstimator(net),
            MultiOutcomeEfficacyEstimator(net),
        )
    return _NET_CACHE[key]


def _set_single_thread_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _map_jobs(fn: Callable, jobs: Sequence[Any], workers: int) -> List[Any]:
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    n_workers = min(workers, len(jobs))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_set_single_thread_blas) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def _episode_metrics(res: EpisodeResult, culprit: int, track_curve: int = 0) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "steps": res.num_perturbations,
        "eq0": res.initial_eq_size,
        "final": len(res.final_eq_set),
        "precision": res.precision,
        "recall": res.recall,
        "localized": float(res.final_eq_set == (culprit,)),
        "cost": sum(st.impact.scalar_cost(LAMBDA) for st in res.trajectory[1:]),
        "ttl_s": res.total_ttl_sec,
        "disruption": res.total_disruption,
    }
    if track_curve > 0:
        rec["eq_curve"] = [len(res.trajectory[min(k, len(res.trajectory) - 1)].eq_set) for k in range(track_curve)]
    return rec


def _summarize_metrics(rows: Sequence[Dict[str, Any]], include_curve: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        m: mean_ci90([r[m] for r in rows])
        for m in ("steps", "eq0", "final", "precision", "recall", "localized", "cost", "ttl_s", "disruption")
    }
    if include_curve:
        mat = np.asarray([r["eq_curve"] for r in rows], dtype=float)
        out["eq_curve_mean"] = [float(x) for x in np.mean(mat, axis=0)]
        if len(rows) > 1:
            out["eq_curve_ci90"] = [float(Z90 * x / np.sqrt(len(rows))) for x in np.std(mat, axis=0, ddof=1)]
        else:
            out["eq_curve_ci90"] = [0.0] * mat.shape[1]
    return out


class _UnitBreakdown(ImpactBreakdown):
    def scalar_cost(self, tradeoff_lambda: float) -> float:
        return 1.0


class UnitCostImpactEstimator(TwoPhaseImpactEstimator):
    """Assigns unit cost C_i = 1 to every perturbation."""

    _UNIT = _UnitBreakdown(0.0, 0.0, 0.0, 0.0)

    def estimate(self, perturbation, expected_drop_prob: float = 1.0) -> ImpactBreakdown:
        return self._UNIT


class _TimedPlanner(Planner):
    """Wraps a planner to record per-round `select_next` elapsed time in milliseconds."""

    def __init__(self, inner: Planner):
        self.inner = inner
        self.name = inner.name
        self.plan_ms: List[float] = []

    def set_node_drop_map(self, p_node_map) -> None:
        if hasattr(self.inner, "set_node_drop_map"):
            self.inner.set_node_drop_map(p_node_map)

    def select_next(self, posteriors, active_pairs, tried_keys, expected_drop_prob):
        t0 = time.perf_counter()
        pert = self.inner.select_next(posteriors, active_pairs, tried_keys, expected_drop_prob)
        self.plan_ms.append((time.perf_counter() - t0) * 1000.0)
        return pert


# ---------------------------------------------------------------------------
# 1. Topology & failure-scenario sweep (Figs 5, 12a-b, Table 6)
# ---------------------------------------------------------------------------

def _sweep_job(args: Tuple[str, str, int]) -> Tuple[str, str, Dict[str, Dict[str, Any]]]:
    topo, sc, t = args
    path = os.path.join(TOPO_DIR, BUILTIN_TOPOLOGIES[topo])
    net, safety, imp, eff = _get_net(topo, path, safety=standard_safety())
    pairs, bad = sample_valid_fault(net, np.random.default_rng([_topo_seed(topo), SCENARIO_SEED[sc], t]), 1)
    spec = FailureSpec(faulty_node=bad, affected_pairs=pairs, **SCENARIOS[sc])
    bg = spec.unit_bad_prob(False)
    curve_len = 16 if (topo == "Clos-K20" and sc == "blackhole") else 0

    runs = {
        "FIVES": (
            PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA),
            MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=bg),
        ),
        "NetPilot": (
            CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(1000 + t)),
            SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg),
        ),
        "SmartOp": (
            RandomSafePlanner(net, safety, np.random.default_rng(1000 + t)),
            SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg),
        ),
    }
    out = {}
    for name, (pl, inf) in runs.items():
        res = run_episode(net, spec, pl, inf, imp, np.random.default_rng(900 + t))
        out[name] = _episode_metrics(res, bad, track_curve=curve_len)
    return topo, sc, out


def run_sweep(trials: int = 200, workers: int = 1) -> Dict[str, Any]:
    jobs = [(topo, sc, t) for topo in MAIN_TOPOS for sc in SCENARIOS for t in range(trials)]
    jobs += [(topo, "blackhole", t) for topo in EXTRA_TOPOS for t in range(trials)]
    buckets: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(
        lambda: {"FIVES": [], "NetPilot": [], "SmartOp": []}
    )
    for topo, sc, rec in _map_jobs(_sweep_job, jobs, workers):
        for scheme, val in rec.items():
            buckets[(topo, sc)][scheme].append(val)

    summary: Dict[str, Any] = {}
    for (topo, sc), per_scheme in sorted(buckets.items()):
        include_curve = topo == "Clos-K20" and sc == "blackhole"
        summary.setdefault(topo, {})[sc] = {
            "n": len(per_scheme["FIVES"]),
            **{s: _summarize_metrics(per_scheme[s], include_curve=include_curve) for s in ("FIVES", "NetPilot", "SmartOp")},
        }
    return summary


# ---------------------------------------------------------------------------
# 2. Campus network sweep (Figs 6a-b, 11b)
# ---------------------------------------------------------------------------

def _campus_job(t: int) -> List[Tuple[str, str, Dict[str, float]]]:
    base = standard_safety()
    net, *_ = _get_net("campus", os.path.join(TOPO_DIR, "campus.edgelist"), safety=base)
    net.safety = base
    nodes = np.array(sorted(net.switch_nodes))
    pairs, bad = sample_valid_fault(net, np.random.default_rng([7, 1, t]), 1)
    spec = FailureSpec(faulty_node=bad, affected_pairs=pairs, **SCENARIOS["blackhole"])
    bg = spec.unit_bad_prob(False)
    order = {k: np.random.default_rng([7, 2 + i, t]).permutation(nodes) for i, k in enumerate(("drain", "reset", "probe"))}

    rows: List[Tuple[str, str, Dict[str, float]]] = []
    for frac in CAMPUS_FRACS:
        bans = {f"{k}_banned_nodes": frozenset(int(x) for x in order[k][: int(round(frac * len(nodes)))]) for k in order}
        net.safety = dataclasses.replace(base, **bans)
        safety, imp, eff = SafetyFilter(net), TwoPhaseImpactEstimator(net), MultiOutcomeEfficacyEstimator(net)
        runs = {
            "FIVES": (PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA), MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=bg)),
            "FIVES-setreduce": (PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA), SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg)),
            "NetPilot": (CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(1000 + t)), SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg)),
            "SmartOp": (RandomSafePlanner(net, safety, np.random.default_rng(1000 + t)), SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg)),
        }
        fk = f"{frac:.1f}"
        for scheme, (pl, inf) in runs.items():
            res = run_episode(net, spec, pl, inf, imp, np.random.default_rng(900 + t))
            final_n = len(res.final_eq_set)
            rows.append((
                fk,
                scheme,
                {
                    "metric": float(res.num_perturbations + (final_n / 2.0 if final_n > 1 else 0.0)),
                    "steps": float(res.num_perturbations),
                    "D": float(final_n),
                    "eq0": float(res.initial_eq_size),
                    "precision": float(res.precision),
                    "recall": float(res.recall),
                    "exact": float(res.final_eq_set == (bad,)),
                    "time": float(res.total_ttl_sec),
                    "disrupt": float(res.total_disruption),
                },
            ))
    return rows


def run_campus(trials: int = 200, workers: int = 1) -> Dict[str, Any]:
    buckets: Dict[Tuple[str, str], List[Dict[str, float]]] = collections.defaultdict(list)
    for batch in _map_jobs(_campus_job, list(range(trials)), workers):
        for fk, scheme, rec in batch:
            buckets[(fk, scheme)].append(rec)

    summary: Dict[str, Any] = {}
    for frac in CAMPUS_FRACS:
        fk = f"{frac:.1f}"
        summary[fk] = {}
        for scheme in ("FIVES", "FIVES-setreduce", "NetPilot", "SmartOp"):
            sub = buckets[(fk, scheme)]
            summary[fk][scheme] = {
                "n": len(sub),
                **{c: mean_ci90([r[c] for r in sub]) for c in ("metric", "steps", "D", "eq0", "precision", "recall", "exact", "time", "disrupt")},
            }
    return summary


# ---------------------------------------------------------------------------
# 3. ML training cluster (Fig 6c)
# ---------------------------------------------------------------------------

def _write_ml_cluster_edgelist(path: str) -> None:
    def tor(p: int, t: int) -> int:
        return p * _ML_TORS + t

    def agg(p: int, k: int) -> int:
        return _ML_PODS * _ML_TORS + p * _ML_PLANES + k

    def core(k: int, c: int) -> int:
        return _ML_PODS * _ML_TORS + _ML_PODS * _ML_PLANES + k * _ML_CORES_PER_PLANE + c

    lines: List[str] = []
    for p in range(_ML_PODS):
        for t in range(_ML_TORS):
            for k in range(_ML_PLANES):
                lines.append(f"{tor(p, t)} {agg(p, k)}")
        for k in range(_ML_PLANES):
            for c in range(_ML_CORES_PER_PLANE):
                lines.append(f"{agg(p, k)} {core(k, c)}")
    host = 10000
    for p in range(_ML_PODS):
        for t in range(_ML_TORS):
            for _ in range(_ML_SERVERS):
                lines.append(f"{host}->{tor(p, t)}")
                host += 1
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _meta_job(args: Tuple[str, int, int]) -> Dict[str, Dict[str, float]]:
    topo_path, shard, t0 = args
    all_sw = frozenset(range(_ML_NUM_SWITCHES))
    net, safety, imp, eff = _get_net(
        f"ml_cluster_{topo_path}",
        topo_path,
        dlb_routing=True,
        safety=standard_safety(probe_banned_nodes=all_sw),
    )
    rng = np.random.default_rng(2026 + 1000 * shard)
    src = dst = bad = -1
    for _ in range(t0 + 1):
        p1, p2 = rng.choice(_ML_PODS, 2, replace=False)
        src = int(p1) * _ML_TORS + int(rng.integers(_ML_TORS))
        dst = int(p2) * _ML_TORS + int(rng.integers(_ML_TORS))
        interior = sorted({n for path in net.shortest_paths(src, dst) for n in path[1:-1]})
        bad = int(interior[int(rng.integers(len(interior)))])

    trial = shard * 1000 + t0
    spec = FailureSpec(FailureMode.SILENT_DROP, bad, ((src, dst),), drop_prob=0.03)
    runs = {
        "FIVES": (PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA), MultiRoundBayesianPGM(net, path_aware=False)),
        "NetPilot + Bayes": (
            CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(100 + trial)),
            MultiRoundBayesianPGM(net, path_aware=False),
        ),
        "NetPilot": (
            CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(100 + trial)),
            SetIntersectionInference(net, path_aware=False),
        ),
        "SmartOp": (
            RandomSafePlanner(net, safety, np.random.default_rng(100 + trial)),
            SetIntersectionInference(net, path_aware=False),
        ),
    }
    out: Dict[str, Dict[str, float]] = {}
    for scheme, (pl, inf) in runs.items():
        res = run_episode(net, spec, pl, inf, imp, np.random.default_rng(500 + trial))
        out[scheme] = {
            "steps": float(res.num_perturbations),
            "final": float(len(res.final_eq_set)),
            "exact": float(res.final_eq_set == (bad,)),
            "recall": float(res.recall),
            "precision": float(res.precision),
            "ttl_s": float(res.total_ttl_sec),
            "disruption": float(res.total_disruption),
        }
    return out


def run_meta(trials_per_shard: int = 5, shards: int = 4, workers: int = 1) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        topo_path = os.path.join(tmpdir, "ml_cluster.edgelist")
        _write_ml_cluster_edgelist(topo_path)
        jobs = [(topo_path, sh, t0) for sh in range(shards) for t0 in range(trials_per_shard)]
        results = _map_jobs(_meta_job, jobs, workers)

    n = len(results)
    summary: Dict[str, Any] = {"n": n}
    for scheme in ("FIVES", "NetPilot + Bayes", "NetPilot", "SmartOp"):
        rows = [r[scheme] for r in results]
        summary[scheme] = {
            "steps": mean_ci90([r["steps"] for r in rows]),
            "final": mean_ci90([r["final"] for r in rows]),
            "isolated_count": int(sum(1 for r in rows if r["exact"] == 1.0)),
            "recall": float(np.mean([r["recall"] for r in rows])),
            "precision": float(np.mean([r["precision"] for r in rows])),
            "ttl_s": float(np.mean([r["ttl_s"] for r in rows])),
            "disruption": float(np.mean([r["disruption"] for r in rows])),
        }
    return summary


# ---------------------------------------------------------------------------
# 4. Optimality gap on WAN topologies (Figs 8a-b, Table 5)
# ---------------------------------------------------------------------------

def _opt_topo_job(args: Tuple[str, int]) -> Tuple[str, Dict[str, Any]]:
    topo, target_trials = args
    path = os.path.join(TOPO_DIR, f"{topo}.edgelist")
    net, safety, imp, eff = _get_net(f"opt_{topo}", path, safety=standard_safety())
    opt_planner = ExactOptimalPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA)
    max_exact = opt_planner.max_exact_size

    rng = np.random.default_rng(77)
    rows: List[Dict[str, Any]] = []
    attempts = 0
    max_attempts = max(target_trials * 40, 200)
    while len(rows) < target_trials and attempts < max_attempts:
        attempts += 1
        pairs, culprit = sample_valid_fault(net, rng, 1)
        on_path = {x for p in net.shortest_paths(*pairs[0]) for x in p}
        if len(on_path) > max_exact:
            continue
        t = len(rows)
        spec = FailureSpec(FailureMode.BLACKHOLE, culprit, pairs, drop_prob=1.0, bg_noise_prob=1.0e-6)
        runs = {
            "OPT": (opt_planner, MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=1.0e-6)),
            "FIVES (k=1)": (PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA, lookahead_k=1), MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=1.0e-6)),
            "FIVES (k=2)": (PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA, lookahead_k=2), MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=1.0e-6)),
            "NetPilot": (CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(1000 + t)), SetIntersectionInference(net, path_aware=False, bg_noise_prob=1.0e-6)),
            "SmartOp": (RandomSafePlanner(net, safety, np.random.default_rng(1000 + t)), SetIntersectionInference(net, path_aware=False, bg_noise_prob=1.0e-6)),
        }
        rec: Dict[str, Any] = {}
        for scheme, (pl, inf) in runs.items():
            res = run_episode(net, spec, pl, inf, imp, np.random.default_rng(900 + t))
            rec[scheme] = {
                "steps": float(res.num_perturbations),
                "cost": float(sum(st.impact.scalar_cost(LAMBDA) for st in res.trajectory[1:])),
                "isolated": float(res.final_eq_set == (culprit,)),
                "eq0": float(res.initial_eq_size),
            }
        rows.append(rec)

    assert len(rows) > 0, f"No tractable OPT instance sampled for {topo}"
    entry: Dict[str, Any] = {
        "n": len(rows),
        "eq0_mean": float(np.mean([r["OPT"]["eq0"] for r in rows])),
    }
    for scheme in ("OPT", "FIVES (k=1)", "FIVES (k=2)", "NetPilot", "SmartOp"):
        st = mean_ci90([r[scheme]["steps"] for r in rows])
        co = mean_ci90([r[scheme]["cost"] for r in rows])
        entry[scheme] = {
            "steps": st["mean"],
            "steps_err": st["ci90"],
            "cost": co["mean"],
            "cost_err": co["ci90"],
            "isolated": float(np.mean([r[scheme]["isolated"] for r in rows])),
        }
    return topo, entry


def run_opt(trials: int = 200, kdl_trials: int = 19, workers: int = 1) -> Dict[str, Any]:
    jobs = [("B4", trials), ("UsC", trials), ("ASN2k", trials), ("Kdl", min(trials, kdl_trials))]
    return dict(_map_jobs(_opt_topo_job, jobs, min(workers, len(jobs))))


# ---------------------------------------------------------------------------
# 5. Inference-engine adapters (Table 4)
# ---------------------------------------------------------------------------

def _adapter_job(args: Tuple[str, str, int]) -> Tuple[str, str, Dict[str, Dict[str, float]]]:
    topo, sc, t = args
    path = os.path.join(TOPO_DIR, BUILTIN_TOPOLOGIES[topo])
    net, safety, imp, eff = _get_net(topo, path, safety=standard_safety())
    pairs, bad = sample_valid_fault(net, np.random.default_rng([_topo_seed(topo), SCENARIO_SEED[sc], t]), 1)
    spec = FailureSpec(faulty_node=bad, affected_pairs=pairs, **SCENARIOS[sc])
    bg = spec.unit_bad_prob(False)
    engines = {
        "Single-fault": MultiRoundBayesianPGM,
        "NetBouncer": NetBouncerAdapter,
        "007": DoubleO7Adapter,
        "SCORE": ScoreAdapter,
        "Set-reduce": SetReduceAdapter,
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, cls in engines.items():
        res = run_episode(
            net,
            spec,
            PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA),
            cls(net, path_aware=False, bg_noise_prob=bg),
            imp,
            np.random.default_rng([_topo_seed(topo), SCENARIO_SEED[sc], t, 99]),
        )
        out[name] = {
            "steps": float(res.num_perturbations),
            "precision": float(res.precision),
            "recall": float(res.recall),
            "exact": float(res.final_eq_set == (bad,)),
            "time": float(res.total_ttl_sec),
        }
    return sc, topo, out


def run_adapters(trials: int = 200, workers: int = 1) -> Dict[str, Any]:
    jobs = [(topo, sc, t) for topo in ADAPTER_TOPOS for sc in SCENARIOS for t in range(trials)]
    buckets: Dict[Tuple[str, str, str], List[Dict[str, float]]] = collections.defaultdict(list)
    for sc, topo, rec in _map_jobs(_adapter_job, jobs, workers):
        for eng, val in rec.items():
            buckets[(sc, topo, eng)].append(val)

    summary: Dict[str, Any] = {}
    for sc in SCENARIOS:
        summary[sc] = {}
        for topo in ADAPTER_TOPOS:
            summary[sc][topo] = {}
            for eng in ("Single-fault", "NetBouncer", "007", "SCORE", "Set-reduce"):
                rows = buckets[(sc, topo, eng)]
                summary[sc][topo][eng] = {
                    m: float(np.mean([r[m] for r in rows])) for m in ("steps", "precision", "recall", "exact", "time")
                }
    return summary


# ---------------------------------------------------------------------------
# 6. Unit-cost (C_i = 1) inference ablation & compute time (Figs 8c, 11a, 12c, step-time)
# ---------------------------------------------------------------------------

def _unitcost_inf_job(args: Tuple[str, int]) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    topo, t = args
    path = os.path.join(TOPO_DIR, BUILTIN_TOPOLOGIES[topo])
    net, safety, _, eff = _get_net(topo, path, safety=standard_safety())
    imp = UnitCostImpactEstimator(net)
    pairs, bad = sample_valid_fault(net, np.random.default_rng([_topo_seed(topo), SCENARIO_SEED["blackhole"], t]), 1)
    spec = FailureSpec(faulty_node=bad, affected_pairs=pairs, **SCENARIOS["blackhole"])
    bg = spec.unit_bad_prob(False)
    track = 11 if topo == "Clos-K20" else 0

    runs = {
        "FIVES (Bayesian)": (
            PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA),
            MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=bg),
        ),
        "FIVES (set-reduce)": (
            PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA),
            SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg),
        ),
        "NetPilot / SmartOp": (
            CheapestFirstOperatorPlanner(net, safety, imp, eff, np.random.default_rng(1000 + t)),
            SetIntersectionInference(net, path_aware=True, bg_noise_prob=bg),
        ),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for scheme, (pl, inf) in runs.items():
        res = run_episode(net, spec, pl, inf, imp, np.random.default_rng(900 + t))
        final_n = len(res.final_eq_set)
        rec: Dict[str, Any] = {
            "metric": float(res.num_perturbations + (final_n / 2.0 if final_n > 1 else 0.0)),
            "steps": float(res.num_perturbations),
            "final": float(final_n),
            "eq0": float(res.initial_eq_size),
        }
        if track > 0:
            rec["curve"] = [len(res.trajectory[min(k, len(res.trajectory) - 1)].eq_set) for k in range(track)]
        out[scheme] = rec
    return topo, out


def _unitcost_time_job(args: Tuple[str, int]) -> Tuple[str, float, Optional[List[Tuple[int, float, float]]]]:
    topo, t = args
    path = os.path.join(TOPO_DIR, BUILTIN_TOPOLOGIES[topo])
    net, safety, _, eff = _get_net(topo, path, safety=standard_safety())
    imp = UnitCostImpactEstimator(net)
    pairs, bad = sample_valid_fault(net, np.random.default_rng([_topo_seed(topo), SCENARIO_SEED["blackhole"], t]), 1)
    spec = FailureSpec(faulty_node=bad, affected_pairs=pairs, **SCENARIOS["blackhole"])
    bg = spec.unit_bad_prob(False)
    timed = _TimedPlanner(PairSplitPlanner(net, safety, imp, eff, tradeoff_lambda=LAMBDA))
    res = run_episode(net, spec, timed, MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=bg), imp, np.random.default_rng(900 + t))
    total_s = float(res.total_compute_ms) / 1000.0
    per_round: Optional[List[Tuple[int, float, float]]] = None
    if topo == "Clos-K18":
        per_round = [(0, float(res.trajectory[0].compute_ms) / 1000.0, 0.0)]
        for idx, st in enumerate(res.trajectory[1:], start=1):
            if idx > 10:
                break
            per_round.append((idx, float(st.compute_ms) / 1000.0, float(timed.plan_ms[idx - 1]) / 1000.0))
    return topo, total_s, per_round


def run_unitcost(trials: int = 200, workers: int = 1, timing_workers: Optional[int] = None) -> Dict[str, Any]:
    if timing_workers is None:
        timing_workers = 1 if trials <= 20 else min(workers, 16)

    inf_jobs = [(topo, t) for topo in UNITCOST_INFERENCE_TOPOS for t in range(trials)]
    inf_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for topo, rec in _map_jobs(_unitcost_inf_job, inf_jobs, workers):
        for scheme, val in rec.items():
            inf_buckets[(topo, scheme)].append(val)

    schemes = ("FIVES (Bayesian)", "FIVES (set-reduce)", "NetPilot / SmartOp")
    inference_steps: Dict[str, Any] = {}
    for topo in UNITCOST_INFERENCE_TOPOS:
        inference_steps[topo] = {}
        for scheme in schemes:
            rows = inf_buckets[(topo, scheme)]
            inference_steps[topo][scheme] = {
                "n": len(rows),
                "metric": mean_ci90([r["metric"] for r in rows]),
                "steps": mean_ci90([r["steps"] for r in rows]),
                "final": mean_ci90([r["final"] for r in rows]),
            }

    inference_devices: Dict[str, Any] = {"rounds": list(range(11)), "series": {}}
    for scheme in schemes:
        mat = np.asarray([r["curve"] for r in inf_buckets[("Clos-K20", scheme)]], dtype=float)
        inference_devices["series"][scheme] = [float(x) for x in np.mean(mat, axis=0)]

    time_jobs = [(topo, t) for topo in CLOS_TOPOS for t in range(trials)]
    size_buckets: Dict[str, List[float]] = collections.defaultdict(list)
    step_total: Dict[int, List[float]] = collections.defaultdict(list)
    step_plan: Dict[int, List[float]] = collections.defaultdict(list)
    for topo, total_s, per_round in _map_jobs(_unitcost_time_job, time_jobs, timing_workers):
        size_buckets[topo].append(total_s)
        if per_round is not None:
            for r_idx, tot_s, pl_s in per_round:
                step_total[r_idx].append(tot_s)
                step_plan[r_idx].append(pl_s)

    size_time = {topo: mean_ci90(size_buckets[topo]) for topo in CLOS_TOPOS}
    rounds_present = sorted(step_total)
    step_time = {
        "topology": "Clos-K18",
        "rounds": rounds_present,
        "counts": [len(step_total[r]) for r in rounds_present],
        "total_s": [float(np.mean(step_total[r])) for r in rounds_present],
        "sequencing_s": [float(np.mean(step_plan[r])) for r in rounds_present],
    }

    return {
        "engine": "MultiRoundBayesianPGM",
        "engine_note": (
            "FlockBayesianNet in fives/flock_pgm.py operates on TraceLogData packet-log traces rather than the "
            "InferenceEngine/TelemetryWindow interface used by NetworkSystem and run_episode, so this benchmark "
            "uses MultiRoundBayesianPGM."
        ),
        "cost_model": "unit (C_i = 1)",
        "scenario": "blackhole",
        "trials": trials,
        "timing_workers": timing_workers,
        "inference_steps": inference_steps,
        "inference_devices": inference_devices,
        "size_time": size_time,
        "step_time": step_time,
    }
