import unittest
from unittest.mock import patch

import numpy as np
import pygame as pg

from game import Drop, Game, Round


class GameTests(unittest.TestCase):
    def test_depth_controls(self):
        with (
            patch("game.DepthCamera") as camera,
            patch("game.scene"),
            patch("game.tones", return_value=[]),
            patch("game.pg.display.set_mode"),
            patch("game.pg.event.pump"),
            patch("game.pg.display.set_caption"),
            patch.object(Game, "draw"),
        ):
            game = Game()

            def feed(x, count):
                depth = np.full((480, 640), 1.8, dtype="f")
                if x is not None:
                    depth[180:280, x - 40 : x + 40] = 0.55
                camera.return_value.read.return_value = depth
                for _ in range(count):
                    game.update(1 / 30)

            feed(None, 40)
            self.assertEqual(game.state, "ready")
            feed(320, 40)
            self.assertEqual(game.state, "playing")
            feed(510, 10)
            self.assertLess(game.round.x, 200)
            feed(130, 10)
            self.assertGreater(game.round.x, 760)
            feed(None, 20)
            paused = game.round.remaining
            feed(None, 20)
            self.assertEqual(game.round.remaining, paused)
            feed(320, 3)
            self.assertLess(game.round.remaining, paused)
            game.key(pg.K_c)
            self.assertIsNone(game.tracker.background)
            game.close()

    def test_combo_and_hits(self):
        game = Round()
        game.spawn = 10
        for _ in range(4):
            game.drops = [Drop(480, 435, 200, False)]
            game.step(0.02)
        self.assertEqual(game.score, 50)
        for i in range(3):
            game.invincible = 0
            game.drops = [Drop(480, 435, 200, True), Drop(480, 435, 200, True)]
            self.assertEqual(game.step(0.02), i == 2)
            self.assertEqual(game.lives, 2 - i)
            self.assertEqual(game.combo, 0)

    def test_timer(self):
        game = Round()
        game.remaining = 0.01
        self.assertTrue(game.step(0.02))
        self.assertEqual(game.remaining, 0)
