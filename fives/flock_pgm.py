"""Flock PGM and baseline trace localizers ported uniformly from legacy C++ algorithms/.

Implements:
- `FlockBayesianNet`: exact port of Flock's single-fault / JLE Bayesian PGM (`bayesian_net.cpp`),
  computing identical log-likelihoods in log-space for numerical stability.
- `DoubleO7Localizer`, `NetBouncerLocalizer`, `ScoreLocalizer`: ports of `doubleO7.cpp`,
  `net_bouncer.cpp`, and `score.cpp`.
- `FlockCalibrator`: port of `flock_calibrate.cpp` parameter grid search.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .trace_data import TraceLogData, load_trace_log, precision_recall

# Calibrated (p1, p2, prior) per topology prefix from legacy `LocalizeViaFlock`
FLOCK_TOPO_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "ft_deg10": (1.0 - 0.005, 5.0e-4, -10.0),
    "ft_deg12": (1.0 - 0.49, 6.0e-4, -20.0),
    "ft_deg14": (1.0 - 0.41, 1.5e-4, -20.0),
    "ft_deg16": (1.0 - 0.49, 1.0e-6, -10.0),
    "ft_deg18": (1.0 - 0.41, 1.0e-6, -10.0),
    "ft_deg20": (1.0 - 0.41, 1.0e-6, -20.0),
    "rg_deg10": (1.0 - 0.73, 1.0e-6, -10.0),
    "rg_deg12": (1.0 - 0.73, 1.0e-6, -10.0),
    "rg_deg14": (1.0 - 0.73, 1.0e-6, -10.0),
    "rg_deg16": (1.0 - 0.73, 1.0e-6, -10.0),
    "rg_deg18": (1.0 - 0.73, 3.0e-4, -10.0),
    "rg_deg20": (1.0 - 0.73, 1.0e-6, -10.0),
    "ASN2k": (1.0 - 0.81, 1.0e-6, -10.0),
    "B4": (1.0 - 0.73, 1.0e-6, -10.0),
    "Kdl": (1.0 - 0.89, 1.0e-6, -10.0),
    "campus": (1.0 - 0.89, 1.0e-6, -10.0),
    "UsC": (1.0 - 0.81, 1.0e-6, -10.0),
}


def _log_bnf_unconditional(naffected: int, npaths: int, log_ival: float) -> float:
    """Compute log(a + b * exp(log_ival)) accurately without float64 overflow."""
    a = (npaths - naffected) / float(npaths)
    b = naffected / float(npaths)
    if a == 0.0:
        return math.log(b) + log_ival
    if b == 0.0:
        return math.log(a)
    la = math.log(a)
    lb = math.log(b) + log_ival
    hi = max(la, lb)
    lo = min(la, lb)
    if hi - lo > 700.0:
        return hi
    return hi + math.log1p(math.exp(lo - hi))


class FlockBayesianNet:
    """Exact Python port of Flock's `BayesianNet` (`algorithms/bayesian_net.cpp`)."""

    def __init__(
        self,
        p1: float = 1.0 - 5.0e-3,
        p2: float = 2.0e-4,
        prior: float = -10.0,
        max_fails: int = 1,
        num_top_hypotheses: int = 50,
        likelihood_tie_tol: float = 1.0e-3,
        use_hack_first_last_link_active: bool = True,
    ):
        self.p1 = p1
        self.p2 = p2
        self.prior = prior
        self.max_fails = max_fails
        self.num_top_hypotheses = num_top_hypotheses
        self.likelihood_tie_tol = likelihood_tie_tol
        self.use_hack_first_last_link_active = use_hack_first_last_link_active

    def set_params(self, params: Sequence[float]) -> None:
        assert len(params) == 3
        self.p1 = float(params[0])
        self.p2 = float(params[1])
        self.prior = float(params[2])

    def _log_prior(self, data: TraceLogData, link_id: int) -> float:
        multiplier = 5 if data.is_link_device(link_id) else 1
        return multiplier * self.prior

    def compute_initial_likelihoods(
        self,
        data: TraceLogData,
        min_start_time_ms: float,
        max_finish_time_ms: float,
        path_known: bool = False,
        traceroute_bad_flows: bool = False,
        active_probes_path_known: bool = False,
    ) -> np.ndarray:
        """Compute single-component log-likelihood + log-prior for every link/device ID."""
        ncomponents = len(data.inverse_links)
        scores = np.zeros(ncomponents, dtype=np.float64)
        if ncomponents == 0:
            return scores

        log_bad_ratio = math.log((1.0 - self.p1) / self.p2)
        log_good_ratio = math.log(self.p1 / (1.0 - self.p2))

        for flow in data.flows:
            if not flow.any_snapshot_before(max_finish_time_ms):
                continue
            if flow.start_time_ms < min_start_time_ms:
                continue
            w_good, w_bad = flow.label_weights(max_finish_time_ms)
            if w_good == 0 and w_bad == 0:
                continue

            flow_paths = flow.get_paths(
                max_finish_time_ms,
                path_known=path_known,
                traceroute_bad_flows=traceroute_bad_flows,
                active_probes_path_known=active_probes_path_known,
            )
            npaths = len(flow_paths)
            if npaths == 0:
                continue

            log_ival = w_bad * log_bad_ratio + w_good * log_good_ratio
            counts: Dict[int, int] = {}
            for path in flow_paths:
                for cmp_id in path:
                    counts[cmp_id] = counts.get(cmp_id, 0) + 1

            for cmp_id, naffected in counts.items():
                scores[cmp_id] += _log_bnf_unconditional(naffected, npaths, log_ival)

            end_ll = _log_bnf_unconditional(npaths, npaths, log_ival)
            if (not self.use_hack_first_last_link_active) or (not data.is_link_device(flow.first_link_id)):
                scores[flow.first_link_id] += end_ll
            if (not self.use_hack_first_last_link_active) or (not data.is_link_device(flow.last_link_id)):
                scores[flow.last_link_id] += end_ll

        for cmp_id in range(ncomponents):
            scores[cmp_id] += self._log_prior(data, cmp_id)

        return scores

    def localize_failures(
        self,
        data: TraceLogData,
        min_start_time_ms: float = 0.0,
        max_finish_time_ms: float = 1.0e9,
        path_known: bool = False,
        traceroute_bad_flows: bool = False,
        active_probes_path_known: bool = False,
    ) -> Tuple[Set[int], List[Tuple[float, Tuple[int, ...]]]]:
        """Run Flock's JLE hypothesis search (`MAX_FAILS = 1`) and return union of top tied hypotheses."""
        scores = self.compute_initial_likelihoods(
            data,
            min_start_time_ms=min_start_time_ms,
            max_finish_time_ms=max_finish_time_ms,
            path_known=path_known,
            traceroute_bad_flows=traceroute_bad_flows,
            active_probes_path_known=active_probes_path_known,
        )

        # Hypothesis space: empty hypothesis (0.0) plus top-K single-component hypotheses
        ranked: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]
        if len(scores) > 0:
            order = np.argsort(-scores)[: self.num_top_hypotheses]
            for idx in order:
                ranked.append((float(scores[int(idx)]), (int(idx),)))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        highest = ranked[0][0]

        localized: Set[int] = set()
        for ll, hyp in ranked[: self.num_top_hypotheses]:
            if highest - ll <= self.likelihood_tie_tol:
                localized.update(hyp)

        return localized, ranked


class DoubleO7Localizer:
    """Port of 007 vote-based link localization (`algorithms/doubleO7.cpp`)."""

    def localize_failures(
        self,
        data: TraceLogData,
        max_finish_time_ms: float = 1.0e9,
        top_k: int = 1,
    ) -> Set[int]:
        votes: Dict[int, float] = {}
        for flow in data.flows:
            if flow.packets_lost(max_finish_time_ms) <= 0:
                continue
            assert flow.path_taken is not None
            path = list(flow.path_taken) + [flow.first_link_id, flow.last_link_id]
            weight = 1.0 / float(max(1, len(path)))
            for lid in path:
                votes[lid] = votes.get(lid, 0.0) + weight
        if not votes:
            return set()
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        cutoff = ranked[min(top_k - 1, len(ranked) - 1)][1]
        return {lid for lid, sc in ranked if sc >= cutoff - 1.0e-9}


class NetBouncerLocalizer:
    """Port of NetBouncer iterative coordinate-descent link failure estimator (`net_bouncer.cpp`)."""

    def __init__(self, n_iters: int = 40, fail_threshold: float = 0.5):
        self.n_iters = n_iters
        self.fail_threshold = fail_threshold

    def localize_failures(
        self,
        data: TraceLogData,
        max_finish_time_ms: float = 1.0e9,
    ) -> Set[int]:
        nlinks = len(data.inverse_links)
        if nlinks == 0:
            return set()
        x = np.full(nlinks, 0.99, dtype=np.float64)
        obs: List[Tuple[Tuple[int, ...], float]] = []
        for flow in data.flows:
            sent = flow.packets_sent(max_finish_time_ms)
            if sent <= 0 or flow.path_taken is None:
                continue
            lost = flow.packets_lost(max_finish_time_ms)
            path = tuple(flow.path_taken)
            obs.append((path, max(0.0, 1.0 - lost / float(sent))))

        if not obs:
            return set()

        for _ in range(self.n_iters):
            num = np.zeros(nlinks, dtype=np.float64)
            den = np.zeros(nlinks, dtype=np.float64)
            for path, y_p in obs:
                prod_all = 1.0
                for lid in path:
                    prod_all *= x[lid]
                for lid in path:
                    prod_other = prod_all / max(1.0e-9, x[lid])
                    num[lid] += y_p * prod_other
                    den[lid] += prod_other * prod_other
            mask = den > 1.0e-12
            x[mask] = np.clip(num[mask] / den[mask], 1.0e-4, 1.0)

        return {lid for lid in range(nlinks) if (1.0 - x[lid]) >= self.fail_threshold}


class ScoreLocalizer:
    """Port of SCORE greedy set-cover fault localization (`algorithms/score.cpp`)."""

    def localize_failures(
        self,
        data: TraceLogData,
        max_finish_time_ms: float = 1.0e9,
    ) -> Set[int]:
        bad_flows: List[Set[int]] = []
        good_count: Counter[int] = Counter()
        for flow in data.flows:
            if flow.path_taken is None:
                continue
            comps = set(flow.path_taken)
            if flow.packets_lost(max_finish_time_ms) > 0:
                bad_flows.append(comps)
            else:
                for lid in comps:
                    good_count[lid] += 1

        uncovered = set(range(len(bad_flows)))
        chosen: Set[int] = set()
        while uncovered:
            hit_counts: Counter[int] = Counter()
            for fi in uncovered:
                for lid in bad_flows[fi]:
                    hit_counts[lid] += 1
            best_lid = max(
                hit_counts.keys(),
                key=lambda lid: (hit_counts[lid] / float(hit_counts[lid] + good_count[lid]), hit_counts[lid]),
            )
            chosen.add(best_lid)
            uncovered = {fi for fi in uncovered if best_lid not in bad_flows[fi]}
        return chosen


class FlockCalibrator:
    """Exact port of `faultference/flock_calibrate.cpp` parameter sweep."""

    @staticmethod
    def default_param_grid() -> List[Tuple[float, float, float]]:
        params: List[Tuple[float, float, float]] = []
        eps = 1.0e-10
        p1c = 1.0e-2
        while p1c <= 97.0e-2 + eps:
            p2 = 1.0e-6
            while p2 <= 1500.0e-6 + eps:
                if p2 < p1c - 0.5e-3:
                    for nprior in (10.0, 20.0):
                        params.append((1.0 - p1c, p2, -nprior))
                p2 += 150.0e-6
            p1c += 8.0e-2
        return params

    def calibrate(
        self,
        topo_traces: Sequence[Tuple[str, str]],
        min_start_time_ms: float = 0.0,
        max_finish_time_ms: float = 1.0e9,
        param_grid: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float], List[Tuple[Tuple[float, float, float], Tuple[float, float]]]]:
        grid = list(param_grid) if param_grid is not None else self.default_param_grid()
        logs = [
            load_trace_log(trace_f, topo_f, input_flow_type="APPLICATION_FLOWS")
            for topo_f, trace_f in topo_traces
        ]
        # Pre-aggregate per-flow (w_good, w_bad, npaths, cmp_counts, end_links) once per trace
        # so sweeping the full parameter grid runs in vectorized NumPy.
        precomp = []
        for data in logs:
            ncomp = len(data.inverse_links)
            dev_mult = np.array([5.0 if data.is_link_device(i) else 1.0 for i in range(ncomp)], dtype=np.float64)
            cmp_ids: List[int] = []
            w_goods: List[int] = []
            w_bads: List[int] = []
            fracs: List[float] = []
            for flow in data.flows:
                if not flow.any_snapshot_before(max_finish_time_ms) or flow.start_time_ms < min_start_time_ms:
                    continue
                wg, wb = flow.label_weights(max_finish_time_ms)
                if wg == 0 and wb == 0:
                    continue
                fpaths = flow.get_paths(max_finish_time_ms)
                npaths = len(fpaths)
                if npaths == 0:
                    continue
                counts: Dict[int, int] = {}
                for path in fpaths:
                    for cid in path:
                        counts[cid] = counts.get(cid, 0) + 1
                for cid, naff in counts.items():
                    cmp_ids.append(cid)
                    w_goods.append(wg)
                    w_bads.append(wb)
                    fracs.append(naff / float(npaths))
                if not data.is_link_device(flow.first_link_id):
                    cmp_ids.append(flow.first_link_id)
                    w_goods.append(wg)
                    w_bads.append(wb)
                    fracs.append(1.0)
                if not data.is_link_device(flow.last_link_id):
                    cmp_ids.append(flow.last_link_id)
                    w_goods.append(wg)
                    w_bads.append(wb)
                    fracs.append(1.0)
            precomp.append((
                data,
                data.get_failed_link_ids(),
                ncomp,
                dev_mult,
                np.array(cmp_ids, dtype=np.int64),
                np.array(w_goods, dtype=np.float64),
                np.array(w_bads, dtype=np.float64),
                np.array(fracs, dtype=np.float64),
            ))

        results: List[Tuple[Tuple[float, float, float], Tuple[float, float]]] = []
        for params in grid:
            p1, p2, prior = params
            log_bad = math.log((1.0 - p1) / p2)
            log_good = math.log(p1 / (1.0 - p2))
            precs: List[float] = []
            recs: List[float] = []
            for data, failed_ids, ncomp, dev_mult, cids, wgs, wbs, fracs in precomp:
                scores = dev_mult * prior
                if len(cids) > 0:
                    log_ival = wbs * log_bad + wgs * log_good
                    a = 1.0 - fracs
                    # log(a + b * exp(log_ival)) vectorized safely
                    lb = np.log(fracs) + log_ival
                    contrib = np.where(a == 0.0, lb, np.logaddexp(np.log(np.where(a > 0.0, a, 1.0)), lb))
                    np.add.at(scores, cids, contrib)
                order = np.argsort(-scores)[:50]
                ranked: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]
                for idx in order:
                    ranked.append((float(scores[int(idx)]), (int(idx),)))
                ranked.sort(key=lambda item: (-item[0], item[1]))
                highest = ranked[0][0]
                loc: Set[int] = set()
                for ll, hyp in ranked[:50]:
                    if highest - ll <= 1.0e-3:
                        loc.update(hyp)
                pr = precision_recall(failed_ids, loc, data)
                precs.append(pr[0])
                recs.append(pr[1])
            results.append((params, (float(np.mean(precs)), float(np.mean(recs)))))

        recall_threshold = 0.95
        best_param: Optional[Tuple[float, float, float]] = None
        best_acc = (0.0, 0.0)
        while best_param is None and recall_threshold >= -1.0e-9:
            for params, acc in results:
                if acc[1] >= recall_threshold and acc[0] > best_acc[0]:
                    best_param = params
                    best_acc = acc
            recall_threshold -= 0.05

        if best_param is None:
            best_param, best_acc = results[0]
        return best_param, best_acc, results
