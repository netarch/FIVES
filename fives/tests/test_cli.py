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


if __name__ == "__main__":
    unittest.main()
