import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from density import BLOCK, N, cases, fixture, header, profile, timed


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"

    def test_partial_and_decimal_positions(self):
        x = np.zeros(BLOCK + 1, dtype="u1")
        y = x.copy()
        p = [1, 9, 10, 99, 100, 65536, 65537]
        y[np.array(p) - 1] = 1
        h = header([("a", "U8", len(x), 1)])
        self.a.write_bytes(h + x.tobytes())
        self.b.write_bytes(h + y.tobytes())
        info = profile(self.a, self.b)
        self.assertEqual(
            info["record_bytes"],
            sum(len(f"a\t{i}\t.\t00\t01\t.\tPASS\t.\n") for i in p),
        )
        self.assertEqual(info["touched"], 2)
        self.assertEqual(info["changed"], 7)

    def test_repartition(self):
        x = np.zeros(4 * N, dtype="<u2")
        fixture(self.a, x)
        x[2 * N - 1 : 2 * N + 1] = 1
        self.b.write_bytes(
            header([(f"layer.{i}.weight", "BF16", N, 2) for i in range(4)])
            + x.tobytes()
        )
        result = profile(self.a, self.b)
        self.assertEqual((result["changed"], result["touched"]), (2, 2))

    def test_guard(self):
        x = np.zeros(4 * N, dtype="<u2")
        fixture(self.a, x)
        for name, change in cases(43):
            if name in ("last_cached", "first_replay"):
                y = x.copy()
                y[change] = 1
                path = self.b.parent / name
                fixture(path, y)
                d = profile(self.a, path)
                self.assertEqual(
                    d["predicted_first_replay"],
                    None if name == "last_cached" else 197668,
                )
                self.assertEqual(
                    d["predicted_extra_read"],
                    0 if name == "last_cached" else 14 * BLOCK,
                )

    def test_distribution_and_replay(self):
        x = np.zeros(4 * N, dtype="<u2")
        fixture(self.a, x)
        edits = dict(cases(43))
        self.assertEqual(len(edits), 22)
        for bp, clustered, replay in [(500, 4, False), (1000, 7, True)]:
            for layout, touched in [("cluster", clustered), ("scatter", 64)]:
                key = f"{layout}_{bp}bp"
                y = x.copy()
                y[edits[key]] ^= 1
                path = self.b.parent / key
                fixture(path, y)
                result = profile(self.a, path)
                self.assertEqual(result["changed"], round(len(x) * bp / 10000))
                self.assertEqual(result["touched"], touched)
                self.assertEqual(
                    result["predicted_extra_read"], 2 * BLOCK * touched if replay else 0
                )

    def test_mismatch(self):
        for p, k in [(self.a, "a"), (self.b, "b")]:
            p.write_bytes(header([(k, "U8", 1, 1)]) + b"x")
        with self.assertRaises(ValueError):
            profile(self.a, self.b)

    def test_timer(self):
        ms, rss = timed([sys.executable, "-c", "pass"])
        self.assertGreater(ms, 0)
        self.assertGreater(rss, 0)
        with self.assertRaises(RuntimeError):
            timed([sys.executable, "-c", "exit(1)"])


if __name__ == "__main__":
    unittest.main()
