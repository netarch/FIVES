"""Tests for the likelihood adapters that run 007, NetBouncer, SCORE, and set-reduce in the FIVES loop."""

import os
import unittest

import numpy as np

from fives import (
    DoubleO7Adapter, FailureMode, FailureSpec, FivesPlanner, FlowLinkDrain, MultiOutcomeEfficacyEstimator,
    NetBouncerAdapter, SafetyConfig, SafetyFilter, ScoreAdapter, SetReduceAdapter, TelemetryRecord,
    TelemetryWindow, TwoPhaseImpactEstimator, load_edgelist_network, run_episode,
)
from fives.experiments import TOPO_DIR, sample_valid_fault

ADAPTERS = (NetBouncerAdapter, DoubleO7Adapter, ScoreAdapter, SetReduceAdapter)
NOISE = 1.0e-4


def record(bad, path_weights):
    return TelemetryRecord(pair=(0, 3), is_probe=False, is_mirror=False, mirror_nodes=(), packets_sent=10000,
                           packets_bad=bad, path_weights=path_weights, traced_path=())


def window(perturbation, rec):
    return TelemetryWindow(perturbation=perturbation, records=(rec,), fault_was_active=True)


BOTH = (((0, 1, 3), 0.5), ((0, 2, 3), 0.5))
ONLY_2 = (((0, 2, 3), 1.0),)


class AdapterTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.net = load_edgelist_network(
            os.path.join(TOPO_DIR, "B4.edgelist"), name="B4",
            safety=SafetyConfig(enable_subtle_weight_shifts=False, enable_group_splits=False))

    def engine(self, cls, windows):
        eng = cls(self.net, path_aware=False, bg_noise_prob=NOISE)
        eng.reset([1, 2])
        for w in windows:
            eng.update(w)
        return eng

    def test_symmetric_suspects_stay_together(self):
        for cls in ADAPTERS:
            with self.subTest(cls.__name__):
                self.assertEqual(self.engine(cls, [window(None, record(150, BOTH))]).equivalence_set(), {1, 2})

    def test_drain_favors_the_right_suspect(self):
        drain = FlowLinkDrain(flow_pair=(0, 3), u=0, v=1)
        base = window(None, record(150, BOTH))
        for cls in ADAPTERS:
            for bad, culprit in ((300, 2), (1, 1)):
                with self.subTest(cls.__name__, bad=bad):
                    post = self.engine(cls, [base, window(drain, record(bad, ONLY_2))]).posteriors()
                    self.assertGreater(post[culprit], 0.9)
                    self.assertAlmostEqual(sum(post.values()), 1.0)

    def test_one_noisy_round_does_not_rule_out_the_fault(self):
        drain = FlowLinkDrain(flow_pair=(0, 3), u=0, v=1)
        good, noisy = window(drain, record(300, ONLY_2)), window(drain, record(1, ONLY_2))
        for cls in (DoubleO7Adapter, ScoreAdapter, SetReduceAdapter):
            with self.subTest(cls.__name__):
                eng = self.engine(cls, [window(None, record(150, BOTH)), noisy, good, good])
                self.assertEqual(eng.equivalence_set(cred_mass=0.9), {2})

    def test_full_episode_localizes_black_hole(self):
        s, imp, eff = SafetyFilter(self.net), TwoPhaseImpactEstimator(self.net), MultiOutcomeEfficacyEstimator(self.net)
        pairs, culprit = sample_valid_fault(self.net, np.random.default_rng(3), 1)
        spec = FailureSpec(faulty_node=culprit, affected_pairs=pairs, mode=FailureMode.BLACKHOLE, drop_prob=1.0,
                           bg_noise_prob=1.0e-6)
        for cls in ADAPTERS:
            with self.subTest(cls.__name__):
                res = run_episode(self.net, spec, FivesPlanner(self.net, s, imp, eff, tradeoff_lambda=0.5),
                                  cls(self.net, path_aware=False, bg_noise_prob=1.0e-6), imp, np.random.default_rng(5))
                self.assertEqual(res.recall, 1.0)


if __name__ == "__main__":
    unittest.main()
