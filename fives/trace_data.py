"""Flow-trace data structures and log parser ported uniformly from the legacy C++ utils/ layer.

Reads topology `.edgelist` files and `flow_simulator.py` packet-log (`plog`) traces into
`TraceLogData`, preserving exact link/device-link ID semantics, candidate ECMP paths,
and multi-round trace aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

OFFSET_HOST = 10000
Link = Tuple[int, int]


@dataclass(frozen=True)
class FlowSnapshot:
    snapshot_time_ms: float
    packets_sent: int
    packets_lost: int
    packets_randomly_lost: int


@dataclass
class TraceFlow:
    src: int
    srcport: int
    dest: int
    destport: int
    nbytes: int
    start_time_ms: float
    paths: List[Tuple[int, ...]] = field(default_factory=list)
    path_taken: Optional[Tuple[int, ...]] = None
    first_link_id: int = -1
    last_link_id: int = -1
    snapshots: List[FlowSnapshot] = field(default_factory=list)

    def is_flow_active(self) -> bool:
        return self.src < OFFSET_HOST or self.dest < OFFSET_HOST

    def latest_packets_sent(self) -> int:
        if not self.snapshots:
            return 0
        return self.snapshots[-1].packets_sent

    def latest_packets_lost(self) -> int:
        if not self.snapshots:
            return 0
        return self.snapshots[-1].packets_lost

    def any_snapshot_before(self, finish_time_ms: float) -> bool:
        return bool(self.snapshots) and self.snapshots[0].snapshot_time_ms <= finish_time_ms

    def _latest_snapshot_before(self, max_finish_time_ms: float) -> Optional[FlowSnapshot]:
        chosen: Optional[FlowSnapshot] = None
        for snap in self.snapshots:
            if snap.snapshot_time_ms < max_finish_time_ms:
                chosen = snap
            else:
                break
        return chosen

    def label_weights(self, max_finish_time_ms: float) -> Tuple[int, int]:
        snap = self._latest_snapshot_before(max_finish_time_ms)
        if snap is None:
            return (0, 0)
        return (snap.packets_sent - snap.packets_lost, snap.packets_lost)

    def packets_lost(self, max_finish_time_ms: float) -> int:
        snap = self._latest_snapshot_before(max_finish_time_ms)
        return 0 if snap is None else snap.packets_lost

    def packets_sent(self, max_finish_time_ms: float) -> int:
        snap = self._latest_snapshot_before(max_finish_time_ms)
        return 0 if snap is None else snap.packets_sent

    def traceroute_flow(
        self,
        max_finish_time_ms: float,
        path_known: bool = False,
        traceroute_bad_flows: bool = False,
        active_probes_path_known: bool = False,
    ) -> bool:
        return (
            path_known
            or (traceroute_bad_flows and self.packets_lost(max_finish_time_ms) > 0)
            or (active_probes_path_known and self.is_flow_active())
        )

    def get_paths(
        self,
        max_finish_time_ms: float,
        path_known: bool = False,
        traceroute_bad_flows: bool = False,
        active_probes_path_known: bool = False,
    ) -> List[Tuple[int, ...]]:
        if self.traceroute_flow(
            max_finish_time_ms,
            path_known=path_known,
            traceroute_bad_flows=traceroute_bad_flows,
            active_probes_path_known=active_probes_path_known,
        ):
            assert self.path_taken is not None
            return [self.path_taken]
        return self.paths

    def discard_for_input_type(self, input_flow_type: str) -> bool:
        if input_flow_type == "ALL_FLOWS":
            return False
        if input_flow_type == "ACTIVE_FLOWS":
            return not self.is_flow_active()
        if input_flow_type in ("PROBLEMATIC_FLOWS", "APPLICATION_FLOWS"):
            return self.is_flow_active()
        raise ValueError(f"Unknown input_flow_type: {input_flow_type}")


@dataclass
class TraceLogData:
    links_to_ids: Dict[Link, int] = field(default_factory=dict)
    inverse_links: List[Link] = field(default_factory=list)
    hosts_to_racks: Dict[int, int] = field(default_factory=dict)
    failed_links: Dict[Link, float] = field(default_factory=dict)
    failed_devices: Dict[int, float] = field(default_factory=dict)
    memoized_paths: Dict[Tuple[int, int], List[Tuple[int, ...]]] = field(default_factory=dict)
    flows: List[TraceFlow] = field(default_factory=list)
    max_device: int = -1

    @staticmethod
    def is_node_switch(node: int) -> bool:
        return node < OFFSET_HOST

    def is_link_device(self, link_id: int) -> bool:
        u, v = self.inverse_links[link_id]
        return u == v

    def get_link_id(self, link: Link) -> int:
        if link not in self.links_to_ids:
            lid = len(self.inverse_links)
            self.links_to_ids[link] = lid
            self.inverse_links.append(link)
            if self.is_node_switch(link[0]):
                self.max_device = max(self.max_device, link[0])
            if self.is_node_switch(link[1]):
                self.max_device = max(self.max_device, link[1])
        return self.links_to_ids[link]

    def get_reverse_link_id(self, link_id: int) -> int:
        u, v = self.inverse_links[link_id]
        return self.links_to_ids[(v, u)]

    def add_failed_link(self, link: Link, failparam: float) -> None:
        self.failed_links[link] = failparam
        if link[0] == link[1]:
            self.failed_devices[link[0]] = failparam

    def get_failed_link_ids(self) -> Set[int]:
        return {self.links_to_ids[link] for link in self.failed_links if link in self.links_to_ids}

    def get_all_paths(self, src_rack: int, dest_rack: int) -> List[Tuple[int, ...]]:
        key = (src_rack, dest_rack)
        if key not in self.memoized_paths:
            self.memoized_paths[key] = []
        return self.memoized_paths[key]

    def get_device_level_path(self, flow: TraceFlow, link_path: Sequence[int]) -> List[int]:
        devices: List[int] = []
        for lid in link_path:
            u, v = self.inverse_links[lid]
            if u == v:
                devices.append(u)
            else:
                if not devices or devices[-1] != u:
                    devices.append(u)
                if devices[-1] != v:
                    devices.append(v)
        if not devices:
            u = self.inverse_links[flow.first_link_id][1]
            devices.append(u)
        return devices

    def ids_to_links(self, hypothesis: Set[int]) -> List[Link]:
        return sorted(self.inverse_links[lid] for lid in hypothesis)

    def num_links_of_device(self, device: int) -> int:
        return sum(1 for u, v in self.inverse_links if u == device or v == device)


def _read_link_mappings(topology_file: str, data: TraceLogData) -> None:
    with open(topology_file, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if "->" in line:
                lhs, rhs = line.split("->", 1)
                svr = int(lhs.strip())
                sw = int(rhs.strip())
                data.get_link_id((sw, svr))
                data.get_link_id((svr, sw))
                data.hosts_to_racks[svr] = sw
                data.get_link_id((sw, sw))
            else:
                parts = line.split()
                sw1, sw2 = int(parts[0]), int(parts[1])
                data.get_link_id((sw1, sw2))
                data.get_link_id((sw2, sw1))
                data.get_link_id((sw1, sw1))
                data.get_link_id((sw2, sw2))


def _parse_path_nodes_to_link_ids(
    nodes: Sequence[int],
    data: TraceLogData,
    consider_device_link: bool,
) -> Tuple[int, ...]:
    link_ids: List[int] = []
    prev: Optional[int] = None
    for node in nodes:
        if prev is not None:
            link_ids.append(data.links_to_ids[(prev, node)])
        if consider_device_link:
            link_ids.append(data.links_to_ids[(node, node)])
        prev = node
    return tuple(link_ids)


def load_trace_log(
    trace_file: str,
    topology_file: str,
    input_flow_type: str = "ALL_FLOWS",
    consider_device_link: bool = True,
    flow_delay: bool = False,
    flow_delay_threshold_us: int = 10000,
) -> TraceLogData:
    """Parse a topology `.edgelist` and `flow_simulator.py` trace file into `TraceLogData`."""
    data = TraceLogData()
    _read_link_mappings(topology_file, data)

    # Pre-register self-paths (device -> device) matching C++ ProcessFlowPathLines
    for dev in range(data.max_device + 1):
        if consider_device_link and (dev, dev) in data.links_to_ids:
            data.memoized_paths[(dev, dev)] = [(data.links_to_ids[(dev, dev)],)]
        else:
            data.memoized_paths[(dev, dev)] = []

    raw_flows: List[Tuple[str, Optional[str], List[str]]] = []
    curr_fid: Optional[str] = None
    curr_fpt: Optional[str] = None
    curr_ss: List[str] = []

    with open(trace_file, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("Failing_link "):
                parts = line.split()
                data.add_failed_link((int(parts[1]), int(parts[2])), float(parts[3]))
            elif line.startswith("FP "):
                nodes = [int(tok) for tok in line.split()[1:]]
                assert len(nodes) > 0
                lids = _parse_path_nodes_to_link_ids(nodes, data, consider_device_link)
                key = (nodes[0], nodes[-1])
                if key not in data.memoized_paths:
                    data.memoized_paths[key] = []
                data.memoized_paths[key].append(lids)
            elif line.startswith("FID"):
                if curr_fid is not None:
                    raw_flows.append((curr_fid, curr_fpt, curr_ss))
                curr_fid = line
                curr_fpt = None
                curr_ss = []
            elif line.startswith("FPT "):
                curr_fpt = line
            elif line.startswith("SS "):
                assert curr_fid is not None
                curr_ss.append(line)

    if curr_fid is not None:
        raw_flows.append((curr_fid, curr_fpt, curr_ss))

    for fid_line, fpt_line, ss_lines in raw_flows:
        parts = fid_line.split()
        # FID <src> <dest> <srcrack> <destrack> <srcport> <dstport> <nbytes> <start_time_ms>
        src = int(parts[1])
        dest = int(parts[2])
        srcrack = int(parts[3])
        destrack = int(parts[4])
        srcport = int(parts[5])
        dstport = int(parts[6])
        nbytes = int(parts[7])
        start_time_ms = float(parts[8])

        cand_paths = data.get_all_paths(srcrack, destrack)
        assert len(cand_paths) >= 1

        flow = TraceFlow(
            src=src,
            srcport=srcport,
            dest=dest,
            destport=dstport,
            nbytes=nbytes,
            start_time_ms=start_time_ms,
            paths=cand_paths,
        )

        if fpt_line is not None:
            fpt_nodes = [int(tok) for tok in fpt_line.split()[1:]]
            if not fpt_nodes:
                fpt_nodes = [srcrack]
            flow.first_link_id = data.links_to_ids[(src, fpt_nodes[0])]
            flow.last_link_id = data.links_to_ids[(fpt_nodes[-1], dest)]
            taken = _parse_path_nodes_to_link_ids(fpt_nodes, data, consider_device_link)
            if taken not in cand_paths:
                cand_paths.append(taken)
            flow.path_taken = taken

        for ss_line in ss_lines:
            sp = ss_line.split()
            t_ms = float(sp[1])
            pkts_sent = int(sp[2])
            pkts_lost = int(sp[3])
            pkts_rand_lost = int(sp[4])
            if flow_delay:
                max_delay_us = pkts_rand_lost
                flow.snapshots.append(
                    FlowSnapshot(t_ms, 1, int(max_delay_us > flow_delay_threshold_us), max_delay_us)
                )
            else:
                flow.snapshots.append(FlowSnapshot(t_ms, pkts_sent, pkts_lost, pkts_rand_lost))

        if (
            (flow.is_flow_active() or len(flow.paths) > 0)
            and flow.path_taken is not None
            and flow.latest_packets_sent() > 0
            and not flow.discard_for_input_type(input_flow_type)
        ):
            data.flows.append(flow)

    return data


def aggregate_trace_logs(logs: Sequence[TraceLogData]) -> TraceLogData:
    """Remap links and merge multi-round `TraceLogData` snapshots onto round 0's link IDs."""
    assert len(logs) > 0
    base = logs[0]
    agg = TraceLogData(
        links_to_ids=dict(base.links_to_ids),
        inverse_links=list(base.inverse_links),
        hosts_to_racks=dict(base.hosts_to_racks),
        failed_links=dict(base.failed_links),
        failed_devices=dict(base.failed_devices),
        max_device=base.max_device,
    )

    for trace in logs:
        path_remap: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        for paths in trace.memoized_paths.values():
            for p in paths:
                if p not in path_remap:
                    path_remap[p] = tuple(base.links_to_ids[trace.inverse_links[lid]] for lid in p)

        for f in trace.flows:
            remapped_paths = [
                path_remap[p]
                if p in path_remap
                else tuple(base.links_to_ids[trace.inverse_links[lid]] for lid in p)
                for p in f.paths
            ]
            assert f.path_taken is not None
            remapped_taken = (
                path_remap[f.path_taken]
                if f.path_taken in path_remap
                else tuple(base.links_to_ids[trace.inverse_links[lid]] for lid in f.path_taken)
            )
            agg.flows.append(
                TraceFlow(
                    src=f.src,
                    srcport=f.srcport,
                    dest=f.dest,
                    destport=f.destport,
                    nbytes=f.nbytes,
                    start_time_ms=f.start_time_ms,
                    paths=remapped_paths,
                    path_taken=remapped_taken,
                    first_link_id=base.links_to_ids[trace.inverse_links[f.first_link_id]],
                    last_link_id=base.links_to_ids[trace.inverse_links[f.last_link_id]],
                    snapshots=list(f.snapshots),
                )
            )

    return agg


def read_failures_blackhole(fail_file: str) -> Dict[Tuple[int, int], Tuple[int, float]]:
    """Read `Failing_component <src> <dest> <device> <failparam>` records."""
    fails: Dict[Tuple[int, int], Tuple[int, float]] = {}
    if not os.path.exists(fail_file):
        return fails
    with open(fail_file, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("Failing_component"):
                parts = line.split()
                src, dest, device = int(parts[1]), int(parts[2]), int(parts[3])
                failparam = float(parts[4])
                fails[(src, dest)] = (device, failparam)
    return fails


def read_eq_devices(eq_devices_file: str) -> Set[int]:
    """Read the last recorded equivalence class from `equivalent_devices` (or `{-1}` if absent)."""
    if not os.path.exists(eq_devices_file):
        return {-1}
    lastline = ""
    with open(eq_devices_file, "r", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                lastline = raw.strip()
    if not lastline:
        return {-1}
    start = lastline.find("[")
    end = lastline.find("]", start + 1)
    if start < 0 or end < 0:
        return {-1}
    body = lastline[start + 1 : end].strip()
    if not body:
        return set()
    return {int(tok.strip()) for tok in body.split(",") if tok.strip()}


def precision_recall(
    failed_links: Set[int],
    predicted_hypothesis: Set[int],
    data: TraceLogData,
    misconfigured_acl: bool = False,
) -> Tuple[float, float]:
    """Exact port of C++ `GetPrecisionRecall` (including partial credit for incident links of failed devices)."""
    failed_devices = {data.inverse_links[lid][0] for lid in failed_links if data.is_link_device(lid)}
    failed_pred_devices = {
        data.inverse_links[lid][0] for lid in predicted_hypothesis if data.is_link_device(lid)
    }

    prec = 1.0
    if predicted_hypothesis:
        correct = sum(
            1
            for lid in predicted_hypothesis
            if lid in failed_links
            or data.inverse_links[lid][0] in failed_devices
            or data.inverse_links[lid][1] in failed_devices
        )
        prec = correct / float(len(predicted_hypothesis))

    rec = 1.0
    if failed_links:
        recalled = 0.0
        mult = 2.0 if misconfigured_acl else 1.0
        for lid in predicted_hypothesis:
            u, v = data.inverse_links[lid]
            if lid in failed_links:
                recalled += 1.0
            elif u in failed_devices and u not in failed_pred_devices:
                recalled += mult / float(data.num_links_of_device(u))
            elif v in failed_devices and v not in failed_pred_devices:
                recalled += mult / float(data.num_links_of_device(v))
        rec = recalled / float(len(failed_links))

    return (prec, rec)
