"""Realism gates on a few short sims (trimmed tools/realism/scorecard.py): elbow flips, elbow flare, wrist range."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "realism"))
from scorecard import ARM, frame_metrics  # noqa: E402
from sim2rim.sim.runner import simulate  # noqa: E402


class RealismGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms = []
        for start, seed in (("onehand_dunk", 0), ("finger_roll", 1), ("halfcourt", 2)):
            r = simulate(duration=5, seed=seed, start=start, fps=30)
            _, arms, _ = frame_metrics(r["frames"], 30)
            cls.arms.append(arms.reshape(-1, len(ARM)))
        cls.arms = np.concatenate(cls.arms)
        cls.col = lambda self, n: self.arms[:, ARM.index(n)]

    def test_no_elbow_flips(self):
        flips = self.col("flip")
        self.assertEqual(int(np.nansum(flips)), 0)

    def test_elbow_flare_capped_overhead(self):
        sw, el = self.col("swivel"), self.col("elev")
        raised = sw[(el > 0.35) & ~np.isnan(sw)]
        self.assertGreater(raised.size, 20)
        self.assertLessEqual(np.percentile(raised, 95), 62.0)

    def test_wrist_within_range(self):
        bend = self.col("hand_bend")
        self.assertLessEqual(np.nanmax(bend), 85.5)


if __name__ == "__main__":
    unittest.main()
