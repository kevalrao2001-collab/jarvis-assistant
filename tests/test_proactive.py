"""Phase 3 regression test: proactivity level 2 matches the config default."""
from __future__ import annotations

import unittest

from jarvis.proactive.engine import LEVEL_GATE


class ProactivityGateTest(unittest.TestCase):
    def test_level_two_allows_configured_proactivity(self):
        self.assertEqual(LEVEL_GATE[2], 0.60)


if __name__ == "__main__":
    unittest.main()
