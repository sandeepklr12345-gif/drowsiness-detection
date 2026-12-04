import unittest
from fatigue import ClosureMonitor


class FatigueTests(unittest.TestCase):
    def test_continuous_closure_and_recovery(self):
        monitor = ClosureMonitor()
        states = [monitor.update(0.16, t)[0] for t in (0, 0.5, 1, 1.5)]
        self.assertEqual(states, ["Eyes closing"] * 3 + ["Prolonged eye closure"])
        self.assertEqual(monitor.update(0.30, 2), ("Eyes open", 0))

    def test_missing_data_breaks_continuity(self):
        monitor = ClosureMonitor()
        monitor.update(0.1, 0)
        self.assertEqual(monitor.update(None, 0.8)[0], "Tracking unavailable")
        self.assertEqual(monitor.update(0.1, 1.5)[1], 0)
        self.assertEqual(monitor.update(0.1, 3.5)[1], 0)
