"""Tests without a window: python3 -m unittest test_gui"""
import json
import os
import tempfile
import unittest

import control
import findline
import zone


class Zone(unittest.TestCase):
    def test_good(self):
        self.assertEqual(zone.problem([(0, .5), (1, .5), (1, 1), (0, 1)]), "")
        self.assertEqual(zone.problem([(0, .5), (1, .5), (.5, 1)]), "")

    def test_bad(self):
        self.assertIn("at least 3", zone.problem([(0, 0), (1, 1)]))
        self.assertIn("cross", zone.problem([(0, .5), (1, 1), (1, .5), (0, 1)]))
        self.assertIn("small", zone.problem([(0, .5), (.01, .5), (0, .51)]))

    def test_three_points(self):
        below = zone.half((.2, .5), (.8, .5), (.5, .9))
        self.assertEqual(sorted(below), [(0, .5), (0, 1), (1, .5), (1, 1)])
        self.assertEqual(sorted(zone.half((.8, .5), (.2, .5), (.1, .1))), [(0, 0), (0, .5), (1, 0), (1, .5)])
        for a, b, c in (((.2, .4), (.7, .6), (.5, .9)), ((.5, .1), (.45, .9), (.9, .5)), ((0, 0), (1, 1), (.9, .1)),
                        ((.1, .6), (.6, .95), (.1, .9)), ((.1, .6), (.6, .95), (.9, .1))):
            self.assertEqual(zone.hint([a, b, c]), "")
            new = zone.half(a, b, c)
            self.assertEqual(zone.problem(new), "")
            again = zone.three_points(new)               # the same area when it is opened again
            self.assertAlmostEqual(zone.area(zone.half(*again)), zone.area(new), 3)
            self.assertAlmostEqual(zone.area(new) + zone.area(zone.half(a, b, (2 * a[0] - c[0], 2 * a[1] - c[1]))), 1, 6)

    def test_hints(self):
        self.assertIn("one end", zone.hint([]))
        self.assertIn("other end", zone.hint([(0, .5)]))
        self.assertIn("inside the goal", zone.hint([(0, .5), (1, .5)]))
        self.assertIn("too near", zone.hint([(0, .5), (.05, .5)]))
        self.assertIn("too near", zone.hint([(0, .5), (1, .5), (.5, .51)]))

    def test_area_that_is_no_half(self):
        self.assertEqual(zone.three_points([(.2, .5), (.8, .5), (.8, .9), (.2, .9)]), [])

    def test_nearest(self):
        pts = [(0, .5), (1, .5)]
        self.assertEqual(zone.nearest(pts, .99, .5, .02, .03), 1)
        self.assertIsNone(zone.nearest(pts, .5, .5, .02, .03))


class FindLine(unittest.TestCase):
    def check(self, angle, shift, light, goal_below=True):
        """A white line on noisy grass, with a ball on it. The edge must be right within 2 pixels."""
        import math
        import numpy as np
        w, h = 640, 360
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        d = -(xx - w / 2) * s + (yy - h / 2 - shift) * c      # distance to the middle of the line
        img = np.empty((h, w, 3), np.float32)
        img[:] = (40, 110, 80)
        img[abs(d) < 16] = (235, 215, 230)
        img[(xx - 330) ** 2 + (yy - h / 2 - shift - 25) ** 2 < 40 ** 2] = (225, 225, 225)
        img = img * light + np.random.RandomState(1).normal(0, 12 * light, img.shape)
        side = 1 if goal_below else -1
        middle = (.5 - .3 * side * s, .5 + .3 * side * c)
        old = [(middle[0] + a, middle[1] + b) for a, b in ((0, -.05), (.05, .05), (-.05, .05))]
        pts = findline.find(np.clip(img, 0, 255).astype(np.uint8), old)
        for x, y in pts[:2]:
            dist = -(x * w - w / 2) * s + (y * h - h / 2 - shift) * c
            self.assertLess(abs(dist - 16 * side), 2.0, (angle, shift, pts))
        self.assertEqual(zone.problem(pts), "")

    def test_angles(self):
        for angle in (0, 3, -12, 30, 80, 90, -88):
            self.check(angle, 10, 1.0)

    def test_dark_and_other_side(self):
        self.check(2, -30, 0.5)
        self.check(2, -30, 1.0, goal_below=False)

    def test_no_line(self):
        import numpy as np
        with self.assertRaises(findline.NotFound):
            findline.find(np.random.RandomState(1).randint(30, 80, (360, 640, 3)).astype(np.uint8))


class Backup(unittest.TestCase):
    def test_old_zone_is_kept(self):
        d = tempfile.mkdtemp()
        os.makedirs(d + "/config")
        c = control.Control({"port": 1, "detector_dir": d, "link_dir": d})
        self.assertEqual(c.zone(), [])
        self.assertIsNone(c.backup_file())
        with open(c.zone_file, "w") as f:
            json.dump({"points": [[0, .5], [1, .5], [1, 1]]}, f)
        c._request = lambda path, data=None: None
        c.save_zone([(0, 0), (1, 0), (1, 1)])
        with open(c.backup_file()) as f:
            self.assertEqual(json.load(f)["points"][0], [0, .5])


if __name__ == "__main__":
    unittest.main()
