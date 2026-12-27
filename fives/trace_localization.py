"""Uniform Python trace-based localization & micro-change planning (replaces legacy C++ faultference/).

Provides drop-in parity with `estimator_agg` and `flock_calibrate` while following the uniform
`fives/` package template:
- `TraceRemoveLink`, `TraceActiveProbe`, `TraceReplaceLink` micro-change objects
- `TraceFlockInference` and `TraceSetReduceInference`
- `TraceMicroChangePlanner` (`Intelligent`, `NetPilot`, `Random` x `Steps`, `Cost`, `Time`)
- CLI entrypoints `main_estimator_agg` and `main_flock_calibrate`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import random
import sys
import time
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .flock_pgm import FLOCK_TOPO_PARAMS, FlockBayesianNet, FlockCalibrator
from .trace_data import (
    Link,
    TraceFlow,
    TraceLogData,
    aggregate_trace_logs,
    load_trace_log,
    precision_recall,
    read_eq_devices,
    read_failures_blackhole,
)

SCORE_THRESHOLD = 1.0e-9


@dataclass(frozen=True)
class TraceRemoveLink:
    link: Link
    cost: int = 10
    time_to_diagnose: int = 10

    def format_legacy(self) -> str:
        return f"[MicroChange type REMOVE_LINK ({self.link[0]}, {self.link[1]})]"


@dataclass(frozen=True)
class TraceReplaceLink:
    link: Link
    cost: int = 100
    time_to_diagnose: int = 10

    def format_legacy(self) -> str:
        return f"[MicroChange type REPLACE_LINK ({self.link[0]}, {self.link[1]})]"


@dataclass(frozen=True)
class TraceActiveProbe:
    src: int
    dst: int
    srcport: int
    dstport: int
    nprobes: int
    header_src: int
    header_dst: int
    cost: int = 100
    time_to_diagnose: int = 1

    def format_legacy(self) -> str:
        return (
            f"[MicroChange type ACTIVE_PROBE {self.src} {self.dst} "
            f"{self.srcport} {self.dstport} {self.nprobes} {self.header_src} {self.header_dst}]"
        )


TraceMicroChange = TraceRemoveLink | TraceActiveProbe | TraceReplaceLink


def _load_forbidden_sets() -> Tuple[Set[int], Set[int]]:
    ap_forb: Set[int] = set()
    lr_forb: Set[int] = set()
    forb_dir = os.environ.get("FIVES_FORBIDDEN_DIR", "")
    if not forb_dir:
        return ap_forb, lr_forb
    ap_path = os.path.join(forb_dir, "active-probe")
    if os.path.exists(ap_path):
        with open(ap_path, "r", encoding="utf-8") as fh:
            for tok in fh.read().split():
                ap_forb.add(int(tok))
    lr_path = os.path.join(forb_dir, "link-removal")
    if os.path.exists(lr_path):
        with open(lr_path, "r", encoding="utf-8") as fh:
            for tok in fh.read().split():
                lr_forb.add(int(tok))
    return ap_forb, lr_forb


class TraceFlockInference:
    """Multi-round Flock Bayesian inference over aggregated `TraceLogData` rounds."""

    def localize(
        self,
        logs: Sequence[TraceLogData],
        topo_name: str,
        min_start_time_ms: float,
        max_finish_time_ms: float,
    ) -> Tuple[Set[int], Tuple[float, float]]:
        params = FLOCK_TOPO_PARAMS[topo_name]
        agg = aggregate_trace_logs(logs)
        est = FlockBayesianNet(*params)
        localized_links, _ = est.localize_failures(
            agg,
            min_start_time_ms=min_start_time_ms,
            max_finish_time_ms=max_finish_time_ms,
        )
        pr = precision_recall(logs[0].get_failed_link_ids(), localized_links, logs[0])
        eq_devices = {logs[0].inverse_links[lid][0] for lid in localized_links}
        return eq_devices, pr


class TraceSetReduceInference:
    """Exact port of deterministic set-reduce inference (`LocalizeViaNobody`)."""

    def localize(
        self,
        logs: Sequence[TraceLogData],
        prev_eq_devices: Set[int],
        micro_change: str,
        max_finish_time_ms: float,
    ) -> Set[int]:
        if -1 in prev_eq_devices:
            localized: Set[int] = set()
            for flow in logs[0].flows:
                for path in flow.get_paths(max_finish_time_ms):
                    for lid in path:
                        u, v = logs[0].inverse_links[lid]
                        if u == v:
                            localized.add(u)
            return localized

        localized = set(prev_eq_devices)
        latest = logs[-1]

        if micro_change == "REMOVE_LINK":
            new_devices: Set[int] = set()
            for flow in latest.flows:
                for path in flow.get_paths(max_finish_time_ms):
                    for lid in path:
                        u, v = latest.inverse_links[lid]
                        if u == v:
                            new_devices.add(u)

            base_sent = sum(f.snapshots[0].packets_sent for f in logs[0].flows if not f.is_flow_active())
            base_lost = sum(f.snapshots[0].packets_lost for f in logs[0].flows if not f.is_flow_active())
            curr_sent = sum(f.snapshots[0].packets_sent for f in latest.flows if not f.is_flow_active())
            curr_lost = sum(f.snapshots[0].packets_lost for f in latest.flows if not f.is_flow_active())

            base_rate = (base_lost / float(base_sent)) if base_sent > 0 else 0.0
            curr_rate = (curr_lost / float(curr_sent)) if curr_sent > 0 else 0.0
            se = (
                math.sqrt(base_rate * max(0.0, 1.0 - base_rate) / float(curr_sent))
                if (curr_sent > 0 and base_rate > 0.0)
                else 0.0
            )
            problem_solved = (base_rate > 0.0) and (
                curr_rate <= max(1.0e-4, 0.25 * base_rate)
                or (curr_rate < base_rate - 3.0 * se and curr_lost == 0)
            )
            return (localized - new_devices) if problem_solved else (localized & new_devices)

        if micro_change == "ACTIVE_PROBE":
            new_devices = set()
            probes_lost = 0
            for flow in latest.flows:
                if flow.is_flow_active():
                    for path in flow.get_paths(max_finish_time_ms):
                        for lid in path:
                            u, v = latest.inverse_links[lid]
                            if u == v:
                                new_devices.add(u)
                    probes_lost += flow.snapshots[0].packets_lost
            return (localized & new_devices) if probes_lost > 0 else (localized - new_devices)

        return localized


def _check_no_branch(
    data: TraceLogData,
    flow_paths: Sequence[Tuple[int, ...]],
    src: int,
    dst: int,
) -> bool:
    mpaths = data.get_all_paths(src, dst)
    devices: Set[int] = set()
    for p in mpaths:
        for lid in p:
            u, v = data.inverse_links[lid]
            devices.add(u)
            devices.add(v)

    for p in flow_paths:
        for lid in p:
            u, v = data.inverse_links[lid]
            if v != src and (v in devices) and (u not in devices):
                # Incoming branch: reject if any src->dst path bypasses v
                for mp in mpaths:
                    hits_v = any(
                        data.inverse_links[mid][0] == v or data.inverse_links[mid][1] == v
                        for mid in mp
                    )
                    if not hits_v:
                        return False
            if u != dst and (u in devices) and (v not in devices):
                return False
    return True


def _viable_active_probe_pairs(
    logs: Sequence[TraceLogData],
    max_finish_time_ms: float,
    ap_forbidden: Set[int],
) -> List[Tuple[int, int]]:
    already_probed: Set[Tuple[int, int]] = set()
    for trace in logs[1:]:
        for flow in trace.flows:
            if flow.is_flow_active():
                s = flow.src if trace.is_node_switch(flow.src) else trace.hosts_to_racks[flow.src]
                d = flow.dest if trace.is_node_switch(flow.dest) else trace.hosts_to_racks[flow.dest]
                already_probed.add((s, d))

    pairs: Set[Tuple[int, int]] = set()
    seen_pathsets: Set[int] = set()
    base = logs[0]
    for flow in base.flows:
        if flow.latest_packets_lost() == 0:
            continue
        flow_paths = flow.get_paths(max_finish_time_ms)
        ps_id = id(flow_paths)
        if ps_id in seen_pathsets:
            continue
        seen_pathsets.add(ps_id)
        for path in flow_paths:
            dpath = base.get_device_level_path(flow, path)
            dst = dpath[-1]
            for i in range(len(dpath) - 1):
                src = dpath[i]
                cand = (src, dst)
                if cand in already_probed:
                    continue
                if (
                    base.is_node_switch(src)
                    and base.is_node_switch(dst)
                    and src != dst
                    and (src not in ap_forbidden)
                    and (dst not in ap_forbidden)
                    and _check_no_branch(base, flow_paths, src, dst)
                ):
                    pairs.add(cand)
    return sorted(pairs)


def _used_links(logs: Sequence[TraceLogData], max_finish_time_ms: float) -> List[Link]:
    used: Set[Link] = set()
    for trace in logs:
        for flow in trace.flows:
            for path in flow.get_paths(max_finish_time_ms):
                for lid in path:
                    used.add(trace.inverse_links[lid])
            used.add(trace.inverse_links[flow.first_link_id])
            used.add(trace.inverse_links[flow.last_link_id])
    return sorted(used)


def _previously_removed_links(logs: Sequence[TraceLogData]) -> Set[Link]:
    base = logs[0]
    removed: Set[Link] = set()
    for trace in logs[1:]:
        for link in base.links_to_ids:
            u, v = link
            if (
                u != v
                and base.is_node_switch(u)
                and base.is_node_switch(v)
                and link not in trace.links_to_ids
            ):
                removed.add((u, v))
                removed.add((v, u))
    return removed


def _src_dst_with_max_drops(dropped_flows_per_trace: Sequence[Sequence[TraceFlow]]) -> Tuple[int, int, int, int]:
    counts: Dict[Tuple[int, int, int, int], int] = {}
    best_tup = (-1, -1, 0, 0)
    max_cnt = 0
    for dropped in dropped_flows_per_trace:
        for flow in dropped:
            if not flow.is_flow_active():
                tup = (flow.src, flow.dest, flow.srcport, flow.destport)
                cnt = counts.get(tup, 0) + 1
                counts[tup] = cnt
                if cnt > max_cnt:
                    max_cnt = cnt
                    best_tup = tup
    return best_tup


def _flows_impacted(base: TraceLogData, max_finish_time_ms: float, broken_link: Link) -> float:
    impacted = 0.0
    for flow in base.flows:
        flow_paths = flow.get_paths(max_finish_time_ms)
        inv_n = 1.0 / float(len(flow_paths))
        for path in flow_paths:
            for lid in path:
                if base.inverse_links[lid] == broken_link:
                    impacted += inv_n
    return impacted


def _normalized_score(mc: TraceMicroChange, score: float, minimize_mode: str, flows_impacted: float) -> float:
    if score <= 0.0:
        return 0.0
    if minimize_mode == "Cost":
        score /= float(mc.cost)
    elif minimize_mode == "Time":
        score /= float(mc.time_to_diagnose)
    score /= max(1.0, flows_impacted)
    return score


def _partition_pairs(eq_devices: Set[int], split_sets: Set[FrozenSet[int]]) -> int:
    """Exact port of coloring-based separated-pair count (`GetEqDeviceSetsMeasure`)."""
    colors = {d: 0 for d in eq_devices}
    next_color = 0
    for subset in sorted(split_sets, key=lambda s: sorted(s)):
        remap: Dict[int, int] = {}
        for d in sorted(subset):
            c = colors[d]
            if c not in remap:
                next_color += 1
                remap[c] = next_color
            colors[d] = remap[c]
    counts: Dict[int, int] = {}
    for c in colors.values():
        counts[c] = counts.get(c, 0) + 1
    n = len(eq_devices)
    pairs = sum(cnt * (n - cnt) for cnt in counts.values())
    assert pairs % 2 == 0
    return pairs // 2


class TraceMicroChangePlanner:
    """Uniform Python planner porting `GetMicroChange` across Intelligent, NetPilot, and Random modes."""

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng if rng is not None else random.Random()

    def _eval_active_probe(
        self,
        base: TraceLogData,
        eq_devices: Set[int],
        src_dst: Tuple[int, int],
    ) -> Tuple[int, FrozenSet[int]]:
        ap_paths = base.get_all_paths(src_dst[0], src_dst[1])
        devices_in_path: Set[int] = set()
        for path in ap_paths:
            for lid in path:
                u, v = base.inverse_links[lid]
                devices_in_path.add(u)
                devices_in_path.add(v)
        filtered = frozenset(eq_devices & devices_in_path)
        pairs = len(filtered) * (len(eq_devices) - len(filtered))
        return pairs, filtered

    def _eval_link_removal(
        self,
        base: TraceLogData,
        dropped_flows_0: Sequence[TraceFlow],
        eq_devices: Set[int],
        eq_device_sets: Set[FrozenSet[int]],
        link: Link,
        max_finish_time_ms: float,
    ) -> Tuple[int, Set[FrozenSet[int]]]:
        lid = base.links_to_ids[link]
        rlid = base.get_reverse_link_id(lid)
        removed = {lid, rlid}
        result_sets = set(eq_device_sets)
        for flow in dropped_flows_0:
            flow_eq: Set[int] = set()
            for path in flow.get_paths(max_finish_time_ms):
                if lid in path or rlid in path:
                    continue
                for dev in base.get_device_level_path(flow, path):
                    if dev in eq_devices:
                        flow_eq.add(dev)
            result_sets.add(frozenset(flow_eq))
        return _partition_pairs(eq_devices, result_sets), result_sets

    def _build_probe_mc(
        self,
        base: TraceLogData,
        dropped_flows: Sequence[Sequence[TraceFlow]],
        src_dst: Tuple[int, int],
    ) -> TraceActiveProbe:
        hsrc, hdst, srcport, dstport = _src_dst_with_max_drops(dropped_flows)
        dst = src_dst[1]
        if (not base.is_node_switch(hdst)) and base.hosts_to_racks.get(hdst) == dst:
            dst = hdst
        return TraceActiveProbe(
            src=src_dst[0],
            dst=dst,
            srcport=srcport,
            dstport=dstport,
            nprobes=10,
            header_src=hsrc,
            header_dst=hdst,
        )

    def select_next(
        self,
        logs: Sequence[TraceLogData],
        dropped_flows: Sequence[Sequence[TraceFlow]],
        eq_devices: Set[int],
        sequence_mode: str,
        minimize_mode: str,
        max_finish_time_ms: float,
    ) -> Tuple[TraceMicroChange, float]:
        base = logs[0]
        eq_sets: Set[FrozenSet[int]] = {frozenset(eq_devices)}
        ap_forb, lr_forb = _load_forbidden_sets()
        viable_ap = _viable_active_probe_pairs(logs, max_finish_time_ms, ap_forb)
        used = _used_links(logs, max_finish_time_ms)
        prev_removed = _previously_removed_links(logs)

        if sequence_mode == "Intelligent":
            best_ap_pairs = 0
            best_ap_pair = (-1, -1)
            for sd in viable_ap:
                p, _ = self._eval_active_probe(base, eq_devices, sd)
                if p > best_ap_pairs:
                    best_ap_pairs = p
                    best_ap_pair = sd
            if best_ap_pairs > 0 and best_ap_pair[0] != -1:
                ap_mc = self._build_probe_mc(base, dropped_flows, best_ap_pair)
                ap_score = _normalized_score(ap_mc, float(best_ap_pairs), minimize_mode, 1.0)
            else:
                ap_mc = TraceActiveProbe(-1, -1, 0, 0, 0, -1, -1)
                ap_score = 0.0

            best_lr_score = 0.0
            best_lr_link: Link = (-1, -1)
            for link in used:
                if link in prev_removed or link[0] in lr_forb or link[1] in lr_forb:
                    continue
                lid = base.links_to_ids[link]
                if base.is_node_switch(link[0]) and base.is_node_switch(link[1]) and not base.is_link_device(lid):
                    p, _ = self._eval_link_removal(base, dropped_flows[0], eq_devices, eq_sets, link, max_finish_time_ms)
                    if p <= 0:
                        continue
                    mc_tmp = TraceRemoveLink(link)
                    imp = _flows_impacted(base, max_finish_time_ms, link)
                    ns = _normalized_score(mc_tmp, float(p), minimize_mode, imp)
                    if ns > best_lr_score:
                        best_lr_score = ns
                        best_lr_link = link
            lr_mc = TraceRemoveLink(best_lr_link)
            lr_score = best_lr_score
            return (ap_mc, ap_score) if ap_score > lr_score else (lr_mc, lr_score)

        if sequence_mode == "NetPilot":
            best_ap_pairs = 0
            best_ap_pair = (-1, -1)
            for sd in viable_ap:
                p, _ = self._eval_active_probe(base, eq_devices, sd)
                if p > best_ap_pairs:
                    best_ap_pairs = p
                    best_ap_pair = sd
            if best_ap_pairs > 0 and best_ap_pair[0] != -1:
                ap_mc = self._build_probe_mc(base, dropped_flows, best_ap_pair)
                ap_cost = float(ap_mc.cost)
            else:
                ap_mc = TraceActiveProbe(-1, -1, 0, 0, 0, -1, -1)
                ap_cost = math.inf

            min_lr_cost = math.inf
            best_lr_link = (-1, -1)
            for link in used:
                if link in prev_removed or link[0] in lr_forb or link[1] in lr_forb:
                    continue
                lid = base.links_to_ids[link]
                if base.is_node_switch(link[0]) and base.is_node_switch(link[1]) and not base.is_link_device(lid):
                    p, _ = self._eval_link_removal(base, dropped_flows[0], eq_devices, eq_sets, link, max_finish_time_ms)
                    if p <= 0:
                        continue
                    mc_tmp = TraceRemoveLink(link)
                    imp = max(1.0, _flows_impacted(base, max_finish_time_ms, link))
                    c = float(mc_tmp.cost) * imp
                    if c < min_lr_cost:
                        min_lr_cost = c
                        best_lr_link = link
            lr_mc = TraceRemoveLink(best_lr_link)
            if ap_cost < min_lr_cost:
                return ap_mc, (1.0 / max(1.0e-6, ap_cost)) if math.isfinite(ap_cost) else 0.0
            if math.isfinite(min_lr_cost):
                return lr_mc, 1.0 / max(1.0e-6, min_lr_cost)
            return lr_mc, 0.0

        if sequence_mode == "Random":
            nz_ap = [sd for sd in viable_ap if self._eval_active_probe(base, eq_devices, sd)[0] > 0]
            if nz_ap:
                picked_ap = self.rng.choice(nz_ap)
                p_ap, _ = self._eval_active_probe(base, eq_devices, picked_ap)
                ap_mc = self._build_probe_mc(base, dropped_flows, picked_ap)
                ap_score = _normalized_score(ap_mc, float(p_ap), minimize_mode, 1.0)
            else:
                ap_mc = TraceActiveProbe(-1, -1, 0, 0, 0, -1, -1)
                ap_score = 0.0

            nz_lr: List[Tuple[Link, int]] = []
            for link in used:
                if link in prev_removed or link[0] in lr_forb or link[1] in lr_forb:
                    continue
                lid = base.links_to_ids[link]
                if base.is_node_switch(link[0]) and base.is_node_switch(link[1]) and not base.is_link_device(lid):
                    p, _ = self._eval_link_removal(base, dropped_flows[0], eq_devices, eq_sets, link, max_finish_time_ms)
                    if p > 0:
                        nz_lr.append((link, p))
            if nz_lr:
                picked_link, p_lr = self.rng.choice(nz_lr)
                lr_mc = TraceRemoveLink(picked_link)
                imp = _flows_impacted(base, max_finish_time_ms, picked_link)
                lr_score = _normalized_score(lr_mc, float(p_lr), minimize_mode, imp)
            else:
                lr_mc = TraceRemoveLink((-1, -1))
                lr_score = 0.0

            if (self.rng.randint(0, 1) == 1 and ap_score > 0.0) or lr_score == 0.0:
                return ap_mc, ap_score
            return lr_mc, lr_score

        raise ValueError(f"Unknown sequence_mode: {sequence_mode}")


def _fmt_set(vals: Set[int]) -> str:
    return "[" + ", ".join(str(x) for x in sorted(vals)) + "]"


def localize_failure(
    in_topo_traces: Sequence[Tuple[str, str]],
    min_start_time_ms: float,
    max_finish_time_ms: float,
    sequence_mode: str,
    inference_mode: str,
    minimize_mode: str,
    topo_name: str,
    prev_eq_devices: Set[int],
    micro_change: str,
) -> Tuple[Set[int], Optional[TraceMicroChange], float]:
    """Run one localization + planning round on `in_topo_traces` (drop-in for C++ `LocalizeFailure`)."""
    logs = [load_trace_log(trace_f, topo_f, input_flow_type="ALL_FLOWS") for topo_f, trace_f in in_topo_traces]
    dropped_flows = [[f for f in log.flows if f.latest_packets_lost() > 0] for log in logs]

    if inference_mode == "Flock":
        eq_devices, pr = TraceFlockInference().localize(
            logs, topo_name, min_start_time_ms, max_finish_time_ms
        )
        print(f"Output Hypothesis: {_fmt_set(eq_devices)} precision_recall {pr[0]:g} {pr[1]:g}")
    elif inference_mode == "Naive":
        eq_devices = TraceSetReduceInference().localize(
            logs, prev_eq_devices, micro_change, max_finish_time_ms
        )
    else:
        raise ValueError(f"Unknown inference_mode: {inference_mode}")

    print(f"equivalent devices {_fmt_set(eq_devices)} size {len(eq_devices)}")

    planner = TraceMicroChangePlanner()
    mc, score = planner.select_next(
        logs, dropped_flows, eq_devices, sequence_mode, minimize_mode, max_finish_time_ms
    )
    print(f"Dilly dally: {mc.format_legacy()} score {score:g}")
    if score >= SCORE_THRESHOLD and score >= 1.0e-8:
        print(f"Best MicroChange: {mc.format_legacy()} score {score:g}")
        return eq_devices, mc, score
    return eq_devices, None, 0.0


def main_estimator_agg(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    min_start_time_ms = float(args[0]) * 1000.0
    max_finish_time_ms = float(args[1]) * 1000.0
    _nthreads = int(args[2])
    sequence_mode = args[3]
    inference_mode = args[4]
    minimize_mode = args[5]
    topo_name = args[6]
    eq_devices_file = args[7]
    fail_file = args[8]

    prev_eq_devices = read_eq_devices(eq_devices_file)
    _ = read_failures_blackhole(fail_file)

    in_topo_traces: List[Tuple[str, str]] = []
    micro_change = "None"
    idx = 9
    while idx < len(args):
        in_topo_traces.append((args[idx], args[idx + 1]))
        micro_change = args[idx + 2]
        idx += 3

    t0 = time.perf_counter()
    localize_failure(
        in_topo_traces=in_topo_traces,
        min_start_time_ms=min_start_time_ms,
        max_finish_time_ms=max_finish_time_ms,
        sequence_mode=sequence_mode,
        inference_mode=inference_mode,
        minimize_mode=minimize_mode,
        topo_name=topo_name,
        prev_eq_devices=prev_eq_devices,
        micro_change=micro_change,
    )
    elapsed_us = int((time.perf_counter() - t0) * 1.0e6)
    print(f"\nTime taken: {elapsed_us}")
    return 0


def main_flock_calibrate(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    min_start_time_ms = float(args[0]) * 1000.0
    max_finish_time_ms = float(args[1]) * 1000.0
    _nthreads = int(args[2])

    topo_traces: List[Tuple[str, str]] = []
    idx = 3
    while idx < len(args):
        topo_traces.append((args[idx], args[idx + 1]))
        idx += 2

    best_param, best_acc, results = FlockCalibrator().calibrate(
        topo_traces,
        min_start_time_ms=min_start_time_ms,
        max_finish_time_ms=max_finish_time_ms,
    )
    print(f"Num params {len(results)}")
    for params, acc in results:
        print(f"Calibrate [{params[0]:g}, {params[1]:g}, {params[2]:g}] ({acc[0]:g}, {acc[1]:g})")
    print(
        f"Chosen calibrated point [{best_param[0]:g}, {best_param[1]:g}, {best_param[2]:g}] "
        f"with accuracy ({best_acc[0]:g}, {best_acc[1]:g})"
    )
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "calibrate":
        raise SystemExit(main_flock_calibrate(sys.argv[2:]))
    raise SystemExit(main_estimator_agg(sys.argv[1:]))
