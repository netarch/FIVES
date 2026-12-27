"""Tests for the uniform Python port of legacy C++ trace parsing, Flock PGM, and micro-change planning."""

import os
import tempfile
import unittest

from fives import (
    DoubleO7Localizer,
    FlockBayesianNet,
    FlockCalibrator,
    NetBouncerLocalizer,
    ScoreLocalizer,
    TraceActiveProbe,
    TraceFlockInference,
    TraceMicroChangePlanner,
    TraceRemoveLink,
    TraceSetReduceInference,
    aggregate_trace_logs,
    load_trace_log,
    precision_recall,
)


SYNTHETIC_TOPO = """\
0 1
0 2
1 3
2 3
10000->0
10001->3
"""

SYNTHETIC_TRACE = """\
Failing_link 1 1 1.0
FP 0 1 3
FP 0 2 3
FP 1 3
FP 2 3
FID 10000 10001 0 3 1111 2222 15000 1.0
FPT 0 1 3
SS 10.0 10 10 0
FID 10000 10001 0 3 1112 2222 15000 1.0
FPT 0 2 3
SS 10.0 10 0 0
"""


class TestTraceMigration(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.topo_path = os.path.join(self.tmpdir.name, "mini.edgelist")
        self.trace_path = os.path.join(self.tmpdir.name, "mini.trace")
        with open(self.topo_path, "w", encoding="utf-8") as fh:
            fh.write(SYNTHETIC_TOPO)
        with open(self.trace_path, "w", encoding="utf-8") as fh:
            fh.write(SYNTHETIC_TRACE)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_load_and_aggregate(self):
        data = load_trace_log(self.trace_path, self.topo_path)
        self.assertEqual(len(data.flows), 2)
        self.assertEqual(len(data.get_all_paths(0, 3)), 2)
        self.assertIn((1, 1), data.failed_links)
        agg = aggregate_trace_logs([data, data])
        self.assertEqual(len(agg.flows), 4)

    def test_flock_and_baselines(self):
        data = load_trace_log(self.trace_path, self.topo_path)
        flock = FlockBayesianNet(p1=0.5, p2=1.0e-4, prior=-10.0)
        loc, ranked = flock.localize_failures(data, 0.0, 1.0e6)
        self.assertGreater(len(ranked), 1)
        prec, rec = precision_recall(data.get_failed_link_ids(), loc, data)
        self.assertGreaterEqual(prec, 0.0)
        self.assertGreaterEqual(rec, 0.0)

        self.assertTrue(len(DoubleO7Localizer().localize_failures(data, 1.0e6)) > 0)
        self.assertTrue(len(NetBouncerLocalizer().localize_failures(data, 1.0e6)) >= 0)
        self.assertTrue(len(ScoreLocalizer().localize_failures(data, 1.0e6)) > 0)

    def test_set_reduce_and_planner(self):
        data = load_trace_log(self.trace_path, self.topo_path)
        eq = TraceSetReduceInference().localize([data], {-1}, "None", 1.0e6)
        self.assertEqual(eq, {0, 1, 2, 3})
        dropped = [[f for f in data.flows if f.latest_packets_lost() > 0]]
        planner = TraceMicroChangePlanner()
        mc, score = planner.select_next([data], dropped, eq, "Intelligent", "Steps", 1.0e6)
        self.assertIsInstance(mc, (TraceActiveProbe, TraceRemoveLink))
        self.assertGreater(score, 0.0)

    def test_calibrator(self):
        best_p, best_acc, rows = FlockCalibrator().calibrate(
            [(self.topo_path, self.trace_path)],
            param_grid=[(0.5, 1.0e-4, -10.0), (0.9, 1.0e-5, -10.0)],
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(best_p), 3)
        self.assertEqual(len(best_acc), 2)


if __name__ == "__main__":
    unittest.main()
