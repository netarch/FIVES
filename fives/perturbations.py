"""Three-plane perturbation taxonomy and concrete perturbation primitives."""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Union


class PerturbationPlane(Enum):
    TELEMETRY = "telemetry"
    CONTROL = "control"
    PHYSICAL = "physical"


@dataclass(frozen=True)
class Perturbation:
    plane: PerturbationPlane
    kind: str
    key: Tuple

    def short_name(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class ActiveProbe(Perturbation):
    """Switch-to-switch or switch-to-rack 5-tuple spoofed active probe."""

    src_node: int
    dst_node: int
    flow_pair: Tuple[int, int]
    num_probes: int

    def __init__(self, src_node: int, dst_node: int, flow_pair: Tuple[int, int], num_probes: int = 200):
        object.__setattr__(self, "plane", PerturbationPlane.TELEMETRY)
        object.__setattr__(self, "kind", "active_probe")
        object.__setattr__(self, "key", ("active_probe", src_node, dst_node, flow_pair))
        object.__setattr__(self, "src_node", src_node)
        object.__setattr__(self, "dst_node", dst_node)
        object.__setattr__(self, "flow_pair", flow_pair)
        object.__setattr__(self, "num_probes", num_probes)

    def short_name(self) -> str:
        return f"Probe({self.src_node}->{self.dst_node}, pair={self.flow_pair})"


@dataclass(frozen=True)
class PacketMirror(Perturbation):
    """Filtered or unfiltered packet mirroring at one switch or at a subset of switches."""

    nodes: Tuple[int, ...]
    filtered: bool
    flow_pair: Tuple[int, int]

    def __init__(self, nodes: Union[int, Tuple[int, ...]], filtered: bool, flow_pair: Tuple[int, int]):
        node_set = (nodes,) if isinstance(nodes, int) else tuple(sorted(nodes))
        assert len(node_set) > 0 and len(set(node_set)) == len(node_set), f"invalid mirror switches {nodes}"
        object.__setattr__(self, "plane", PerturbationPlane.TELEMETRY)
        object.__setattr__(self, "kind", "packet_mirror")
        # A single switch keeps its plain ID in the key.
        object.__setattr__(self, "key", ("packet_mirror", node_set[0] if len(node_set) == 1 else node_set, filtered, flow_pair))
        object.__setattr__(self, "nodes", node_set)
        object.__setattr__(self, "filtered", filtered)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        mode = "filt" if self.filtered else "raw"
        return f"Mirror({'+'.join(map(str, self.nodes))}, {mode})"

    @property
    def node(self) -> int:
        """The switch of a single-switch mirror. Code that can handle a subset must use `nodes`."""
        assert len(self.nodes) == 1, f"{self.short_name()} covers several switches"
        return self.nodes[0]


@dataclass(frozen=True)
class FlowLinkDrain(Perturbation):
    """Flow-scoped control rule removing directed hop (u, v) for specific flow pair(s)."""

    u: int
    v: int
    flow_pair: Tuple[int, int]

    def __init__(self, u: int, v: int, flow_pair: Tuple[int, int]):
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "flow_link_drain")
        object.__setattr__(self, "key", ("flow_link_drain", u, v, flow_pair))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        return f"FlowDrain({self.u}->{self.v}, pair={self.flow_pair})"


@dataclass(frozen=True)
class FlowGroupSplit(Perturbation):
    """Prefix-scoped WCMP/PBR next-hop-group override draining a subset of next-hops at `u`."""

    u: int
    drained_nexthops: Tuple[int, ...]
    flow_pair: Tuple[int, int]

    def __init__(self, u: int, drained_nexthops: Tuple[int, ...], flow_pair: Tuple[int, int]):
        nh_sorted = tuple(sorted(set(drained_nexthops)))
        assert len(nh_sorted) >= 2
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "flow_group_split")
        object.__setattr__(self, "key", ("flow_group_split", u, nh_sorted, flow_pair))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "drained_nexthops", nh_sorted)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        return f"GroupSplit({self.u}->!{list(self.drained_nexthops)}, pair={self.flow_pair})"


@dataclass(frozen=True)
class SubtleWeightShift(Perturbation):
    """Subtle control perturbation scaling next-hop / replica weight by factor in (0, 1)."""

    u: int
    v: int
    weight_factor: float
    flow_pair: Tuple[int, int]

    def __init__(self, u: int, v: int, weight_factor: float, flow_pair: Tuple[int, int]):
        assert 0.0 < weight_factor < 1.0
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "subtle_weight_shift")
        object.__setattr__(self, "key", ("subtle_weight_shift", u, v, round(weight_factor, 3), flow_pair))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "weight_factor", weight_factor)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        return f"WeightShift({self.u}->{self.v}, w={self.weight_factor:.2f})"


@dataclass(frozen=True)
class FullLinkDrain(Perturbation):
    """Global link drain / IGP cost-out rerouting all transit traffic across (u, v)."""

    u: int
    v: int

    def __init__(self, u: int, v: int):
        a, b = (u, v) if u < v else (v, u)
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "full_link_drain")
        object.__setattr__(self, "key", ("full_link_drain", a, b))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)

    def short_name(self) -> str:
        return f"FullDrain({self.u}<->{self.v})"


@dataclass(frozen=True)
class ComponentReset(Perturbation):
    """Physical/state perturbation rebooting, resetting, or swapping component `node`."""

    node: int

    def __init__(self, node: int):
        object.__setattr__(self, "plane", PerturbationPlane.PHYSICAL)
        object.__setattr__(self, "kind", "component_reset")
        object.__setattr__(self, "key", ("component_reset", node))
        object.__setattr__(self, "node", node)

    def short_name(self) -> str:
        return f"Reset({self.node})"


@dataclass(frozen=True)
class SwitchDisable(Perturbation):
    """Take switch `node` out of forwarding; all traffic routes around it."""

    node: int

    def __init__(self, node: int):
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "switch_disable")
        object.__setattr__(self, "key", ("switch_disable", node))
        object.__setattr__(self, "node", node)

    def short_name(self) -> str:
        return f"Disable({self.node})"


@dataclass(frozen=True)
class StaticRoute(Perturbation):
    """Static route at `u` that pins traffic of `flow_pair` to next hop `v`."""

    u: int
    v: int
    flow_pair: Tuple[int, int]

    def __init__(self, u: int, v: int, flow_pair: Tuple[int, int]):
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "static_route")
        object.__setattr__(self, "key", ("static_route", u, v, flow_pair))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        return f"StaticRoute({self.u}->{self.v}, pair={self.flow_pair})"


@dataclass(frozen=True)
class OspfWeightChange(Perturbation):
    """Set the OSPF cost of link (u, v), in both directions, to `weight` (all other links cost 1).

    Unlike a drain, the link stays up, so it still carries traffic that has no path of equal or lower cost.
    """

    u: int
    v: int
    weight: int

    def __init__(self, u: int, v: int, weight: int):
        assert weight > 1
        a, b = (u, v) if u < v else (v, u)
        object.__setattr__(self, "plane", PerturbationPlane.CONTROL)
        object.__setattr__(self, "kind", "ospf_weight_change")
        object.__setattr__(self, "key", ("ospf_weight_change", a, b, weight))
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "weight", weight)

    def short_name(self) -> str:
        return f"OspfWeight({self.u}<->{self.v}, w={self.weight})"


@dataclass(frozen=True)
class AclCounterPoll(Perturbation):
    """Poll an ACL hit counter for `flow_pair` on the ingress of `node`.

    The counter shows how many of the flow's packets reach `node`, so it exposes losses strictly upstream of
    `node`. It counts packets and cannot show added latency.
    """

    node: int
    flow_pair: Tuple[int, int]

    def __init__(self, node: int, flow_pair: Tuple[int, int]):
        object.__setattr__(self, "plane", PerturbationPlane.TELEMETRY)
        object.__setattr__(self, "kind", "acl_counter_poll")
        object.__setattr__(self, "key", ("acl_counter_poll", node, flow_pair))
        object.__setattr__(self, "node", node)
        object.__setattr__(self, "flow_pair", flow_pair)

    def short_name(self) -> str:
        return f"AclCounter({self.node}, pair={self.flow_pair})"


def observes_path(p: Perturbation, path: Tuple[int, ...]) -> bool:
    """Whether a mirroring switch or an ACL counter of `p` lies on `path`."""
    if isinstance(p, PacketMirror):
        return any(n in path for n in p.nodes)
    assert isinstance(p, AclCounterPoll)
    return p.node in path


def observed_prefix(p: Perturbation, path: Tuple[int, ...]) -> Tuple[int, ...]:
    """Nodes of `path` whose losses a mirror or an ACL counter of `p` can see."""
    if isinstance(p, PacketMirror):
        # Egress mirrors include the switch itself; the last mirroring switch on the path sees the most.
        return path[: max(path.index(n) for n in p.nodes if n in path) + 1]
    idx = path.index(p.node)
    assert isinstance(p, AclCounterPoll)
    return path[:idx]
