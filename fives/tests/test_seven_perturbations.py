"""Tests for the seven perturbation types: routing effect, split, safety, and end-to-end localization.

(a) drain a link / disable a switch, (b) reboot or replace a device, (c) active probe, (d) packet mirror,
(e) static route, (f) OSPF link weight, (g) ACL hit counter.
"""

import unittest

import networkx as nx
import numpy as np

from fives import (
    AclCounterPoll, ActiveProbe, ComponentReset, FailureMode, FailureSpec, FivesPlanner, FlowLinkDrain, FullLinkDrain,
    MultiOutcomeEfficacyEstimator, MultiRoundBayesianPGM, NetworkSystem, OspfWeightChange, PacketMirror, SafetyConfig,
    SafetyFilter, SetIntersectionInference, StaticRoute, SwitchDisable, TwoPhaseImpactEstimator, run_episode,
)

PAIR = (1, 6)
SUSPECTS = [2, 3, 4, 5]
ALL = frozenset(range(1, 7))


def build(g, safety):
    both = [e for u, v in g.edges for e in ((u, v), (v, u))]
    return NetworkSystem(
        name="toy", graph=g, switch_nodes=list(g.nodes), rack_nodes=[1, 6], node_names={n: str(n) for n in g},
        edge_capacities={e: 100.0 for e in both}, edge_loads={e: 0.3 for e in both}, safety=safety,
    )


def toy(**safety):
    """Toy network of Figure 3: 1 -> {2, 3} -> {4, 5} -> 6."""
    g = nx.Graph([(1, 2), (1, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 6), (5, 6)])
    return build(g, SafetyConfig(min_bandwidth_ratio=0.25, **safety))


def share(net, pert, node):
    return sum(w for path, w in net.paths_under_perturbation(PAIR, pert) if node in path)


class SevenPerturbationsTest(unittest.TestCase):

    def test_routing(self):
        net = toy()
        self.assertEqual(share(net, SwitchDisable(4), 4), 0.0)
        self.assertAlmostEqual(share(net, SwitchDisable(4), 5), 1.0)
        self.assertAlmostEqual(share(net, StaticRoute(1, 2, PAIR), 2), 1.0)
        self.assertAlmostEqual(share(net, StaticRoute(1, 2, PAIR), 4), 0.5)
        # Pinning at node 3 only moves the half of the traffic that reaches node 3.
        self.assertAlmostEqual(share(net, StaticRoute(3, 5, PAIR), 3), 0.5)
        self.assertAlmostEqual(share(net, StaticRoute(3, 5, PAIR), 5), 0.75)
        self.assertEqual(net.paths_under_perturbation((2, 6), StaticRoute(1, 2, PAIR)),
                         net.paths_under_perturbation((2, 6), None))
        self.assertEqual(share(net, SwitchDisable(1), 4), 0)

    def test_ospf_weight_keeps_link_usable(self):
        line = build(nx.Graph([(1, 2), (2, 6)]), SafetyConfig())
        self.assertEqual(line.paths_under_perturbation(PAIR, FullLinkDrain(1, 2)), ())
        self.assertEqual(line.paths_under_perturbation(PAIR, OspfWeightChange(1, 2, 10)), (((1, 2, 6), 1.0),))
        ring = build(nx.Graph([(1, 6), (1, 2), (2, 3), (3, 6)]), SafetyConfig())
        self.assertEqual(ring.paths_under_perturbation(PAIR, OspfWeightChange(1, 6, 10)), (((1, 2, 3, 6), 1.0),))
        self.assertEqual(ring.paths_under_perturbation(PAIR, OspfWeightChange(1, 6, 2)), (((1, 6), 1.0),))

    def split(self, net, pert):
        parts = MultiOutcomeEfficacyEstimator(net).partition_suspects(pert, SUSPECTS, [PAIR])
        return sorted(sorted(g) for g in parts.values())

    def test_splits(self):
        net = toy()
        self.assertEqual(self.split(net, SwitchDisable(4)), [[2, 3], [4], [5]])
        self.assertEqual(self.split(net, StaticRoute(1, 2, PAIR)), [[2], [3], [4, 5]])
        # A counter at node 4 sees losses at 2 and 3, but not at 4 itself; an egress mirror also sees 4.
        self.assertEqual(self.split(net, AclCounterPoll(4, PAIR)), [[2, 3], [4, 5]])
        self.assertEqual(self.split(net, PacketMirror(4, True, PAIR)), [[2, 3], [4], [5]])

    def test_mirror_at_several_switches(self):
        net = toy(enable_packet_mirror=True, mirror_filtered_nodes=ALL)
        # Mirrors at 2 and 3 see both upstream switches; 4 and 5 stay in the other set.
        self.assertEqual(self.split(net, PacketMirror((3, 2), True, PAIR)), [[2, 3], [4, 5]])
        self.assertEqual(PacketMirror((3, 2), True, PAIR).key, PacketMirror((2, 3), True, PAIR).key)
        impact = TwoPhaseImpactEstimator(net)
        one, two = impact.estimate(PacketMirror(2, True, PAIR)), impact.estimate(PacketMirror((2, 3), True, PAIR))
        self.assertAlmostEqual(two.apply_disruption, 2 * one.apply_disruption)
        self.assertAlmostEqual(two.obs_disruption, 2 * one.obs_disruption)
        self.assertEqual(two.obs_time_sec, one.obs_time_sec)
        with self.assertRaises(AssertionError):
            PacketMirror((2, 3), True, PAIR).node
        banned = toy(enable_packet_mirror=True, mirror_filtered_nodes=ALL, mirror_banned_nodes=frozenset({3}))
        self.assertFalse(SafetyFilter(banned).is_safe(PacketMirror((2, 3), True, PAIR), [PAIR]))

    def test_mirror_subset_is_chosen_greedily(self):
        def subsets(limit):
            net = toy(enable_packet_mirror=True, mirror_filtered_nodes=ALL, mirror_max_switches=limit)
            return [p.nodes for p in net.candidate_perturbations([PAIR], set(SUSPECTS))
                    if isinstance(p, PacketMirror) and len(p.nodes) > 1]
        self.assertEqual(subsets(1), [])
        # Two switches already give the best split, so a third one is not added.
        self.assertEqual(subsets(2), [(2, 3)])
        self.assertEqual(subsets(4), [(2, 3)])

    def test_disabled_by_default(self):
        kinds = {p.kind for p in toy().candidate_perturbations([PAIR], set(SUSPECTS))}
        self.assertFalse(kinds & {"switch_disable", "static_route", "ospf_weight_change", "acl_counter_poll"})

    def test_safety(self):
        net = toy(acl_counter_nodes=frozenset({4}), drain_banned_nodes=frozenset({5}))
        safe = SafetyFilter(net).is_safe
        self.assertTrue(safe(AclCounterPoll(4, PAIR), [PAIR]))
        self.assertFalse(safe(AclCounterPoll(5, PAIR), [PAIR]))
        self.assertFalse(safe(SwitchDisable(5), [PAIR]))
        self.assertFalse(safe(StaticRoute(2, 5, PAIR), [PAIR]))
        self.assertFalse(safe(OspfWeightChange(2, 5, 10), [PAIR]))
        self.assertTrue(safe(SwitchDisable(4), [PAIR]))

    def test_counter_rejects_latency_faults(self):
        spec = FailureSpec(faulty_node=2, affected_pairs=(PAIR,), mode=FailureMode.HIGH_LATENCY, drop_prob=0.25,
                           latency_inflation_us=50.0, latency_jitter_us=10.0, latency_threshold_us=37.19)
        with self.assertRaises(ValueError):
            toy().simulate_window(spec, AclCounterPoll(4, PAIR), np.random.default_rng(0))

    def test_each_type_drives_localization(self):
        """Each type alone separates at least one pair, and both engines keep the true fault."""
        cases = [FlowLinkDrain(3, 4, PAIR), FullLinkDrain(3, 4), SwitchDisable(4), ComponentReset(4),
                 ActiveProbe(4, 6, PAIR), PacketMirror(4, True, PAIR), StaticRoute(1, 2, PAIR),
                 OspfWeightChange(3, 4, 10), AclCounterPoll(4, PAIR)]
        net = toy()
        for fault in SUSPECTS:
            spec = FailureSpec(faulty_node=fault, affected_pairs=(PAIR,), mode=FailureMode.SILENT_DROP, drop_prob=0.2,
                               bg_noise_prob=1.0e-4)
            for pert in cases:
                eng = MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=1.0e-4)
                eng.reset(SUSPECTS)
                rng = np.random.default_rng(1)
                for p in (None, pert):
                    eng.update(net.simulate_window(spec, p, rng))
                with self.subTest(pert.short_name(), fault=fault):
                    self.assertIn(fault, eng.equivalence_set())
                    self.assertGreater(TwoPhaseImpactEstimator(net).estimate(pert).total_time_sec, 0.0)

    def test_full_episodes_with_all_types(self):
        net = toy(enable_packet_mirror=True, mirror_filtered_nodes=ALL, enable_switch_disable=True,
                  enable_static_routes=True, enable_ospf_weights=True, acl_counter_nodes=ALL)
        safety, cost, eff = SafetyFilter(net), TwoPhaseImpactEstimator(net), MultiOutcomeEfficacyEstimator(net)
        for fault in SUSPECTS:
            spec = FailureSpec(faulty_node=fault, affected_pairs=(PAIR,), mode=FailureMode.BLACKHOLE, drop_prob=1.0,
                               bg_noise_prob=1.0e-6)
            res = run_episode(net, spec, FivesPlanner(net, safety, cost, eff, tradeoff_lambda=0.5),
                              MultiRoundBayesianPGM(net, path_aware=False, bg_noise_prob=1.0e-6), cost,
                              np.random.default_rng(fault))
            self.assertEqual(res.final_eq_set, (fault,))

    def test_set_reduce_accepts_new_types(self):
        net = toy()
        spec = FailureSpec(faulty_node=4, affected_pairs=(PAIR,), mode=FailureMode.BLACKHOLE, drop_prob=1.0,
                           bg_noise_prob=1.0e-6)
        for pert in (SwitchDisable(4), StaticRoute(1, 2, PAIR), OspfWeightChange(3, 4, 10), AclCounterPoll(4, PAIR)):
            eng = SetIntersectionInference(net, path_aware=False, bg_noise_prob=1.0e-6)
            eng.reset(SUSPECTS)
            rng = np.random.default_rng(2)
            eng.update(net.simulate_window(spec, None, rng))
            eng.update(net.simulate_window(spec, pert, rng))
            with self.subTest(pert.short_name()):
                self.assertIn(4, eng.suspects)


if __name__ == "__main__":
    unittest.main()
