import cmath
import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from signal_scout import fft, inspect, plot, read_series


class SignalTests(unittest.TestCase):
    def test_fft_reference(self):
        x = [2, -1, 4, 0, 0, 8, 0, 3]
        for k, value in enumerate(fft(x)):
            direct = sum(v * cmath.exp(-2j * math.pi * i * k / len(x))
                         for i, v in enumerate(x))
            self.assertAlmostEqual(abs(value - direct), 0)
        with self.assertRaises(ValueError):
            fft([1, 2, 3])

    def test_centered_sine(self):
        t = [i / 128 for i in range(256)]
        values = [7 + 2 * math.sin(2 * math.pi * 10 * x) for x in t]
        report, _ = inspect(t, values)
        self.assertAlmostEqual(report.peak.frequency_hz, 10)
        self.assertAlmostEqual(report.peak.amplitude, 2)
        self.assertAlmostEqual(report.ac_rms, math.sqrt(2))
        self.assertAlmostEqual(report.mean, 7)
        self.assertEqual(report.spikes, [])

    def test_non_bin_aligned(self):
        t = [i / 100 for i in range(491)]
        values = [math.sin(2 * math.pi * 17.3 * x) for x in t]
        report, _ = inspect(t, values)
        self.assertAlmostEqual(report.peak.frequency_hz, 17.3, delta=.03)
        self.assertAlmostEqual(report.peak.amplitude, 1, delta=.08)

    def test_nyquist(self):
        t = [i / 128 for i in range(128)]
        report, _ = inspect(t, [(-1)**i for i in range(128)])
        self.assertAlmostEqual(report.peak.amplitude, 1)
        self.assertAlmostEqual(report.peak.frequency_hz, 64)

    def test_constant(self):
        t, values = list(range(31)), [.1] * 31
        report, magnitude = inspect(t, values)
        self.assertIsNone(report.peak)
        self.assertEqual(report.spikes, [])
        ElementTree.fromstring(plot(report, values, magnitude))

    def test_missing_sample(self):
        with self.assertRaises(ValueError):
            inspect([0] + list(range(2, 33)), [1] * 32)

    def test_nonfinite(self):
        for x in [float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                inspect(list(range(32)), [x] * 32)

    def test_single_impulse(self):
        report, _ = inspect(list(range(32)), [0] * 20 + [9] + [0] * 11)
        self.assertEqual([s.index for s in report.spikes], [20])

    def test_example(self):
        t, x = read_series(Path("examples/motor.csv"))
        report, magnitudes = inspect(t, x)
        self.assertAlmostEqual(report.peak.frequency_hz, 6, delta=.01)
        self.assertEqual([s.index for s in report.spikes], [83, 362])
        ElementTree.fromstring(plot(report, x, magnitudes))

    def test_report_cli(self):
        import json
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder, "report.json")
            subprocess.run([sys.executable, "signal_scout.py", "examples/motor.csv", "--json",
                            str(report)], check=True, capture_output=True)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertAlmostEqual(data["peak"]["amplitude"], 2, delta=.01)
            self.assertEqual([s["index"] for s in data["spikes"]], [83, 362])
