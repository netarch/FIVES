"""Tests for the `fives localize` CLI."""

import io
import unittest
from contextlib import redirect_stdout

from fives.cli import main


class CliTest(unittest.TestCase):
    def test_localize_b4_blackhole(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["localize", "--topology", "B4", "--fault", "3", "--pair", "0,11", "--menu", "standard", "--seed", "0"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Topology: B4", out)
        self.assertIn("(initial telemetry)", out)
        self.assertIn("recall=1.00", out)

    def test_localize_auto_pair_and_custom_menu(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["localize", "--topology", "B4", "--fault", "5", "--menu", "probe,drain,reset", "--seed", "1"])
        self.assertEqual(rc, 0)
        self.assertIn("Result:", buf.getvalue())

    def test_localize_unknown_menu_raises(self):
        with self.assertRaises(ValueError):
            main(["localize", "--topology", "B4", "--fault", "3", "--menu", "bogus"])

    def test_reproduce_resolve_targets(self):
        from fives.reproduce import resolve_targets
        plots, tables = resolve_targets(["fig5", "table3"])
        self.assertEqual(plots, ["steps-ft", "steps-rg", "steps-WAN"])
        self.assertEqual(tables, ["table3"])
        all_p, all_t = resolve_targets(None)
        self.assertEqual(len(all_p), 15)
        self.assertEqual(all_t, ["table3", "table4", "table5"])
        with self.assertRaises(ValueError):
            resolve_targets(["testbed"])
        with self.assertRaises(ValueError):
            resolve_targets(["table6"])


if __name__ == "__main__":
    unittest.main()
