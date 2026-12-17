"""Luna Catch — a depth-controlled 60-second arcade game."""

import math
import random
from dataclasses import dataclass

import numpy as np
import pygame as pg

from hand import DepthCamera, HandTracker
from night import GOLD, H, INK, MINT, PINK, SOFT, W, WHITE, scene, ship, star, text


def tones():
    try:
        pg.mixer.init(frequency=44100, size=-16, channels=2)
    except pg.error:
        return []
    sounds = []
    for hz in (155, 523, 659, 784, 1047, 1319):
        t = np.arange(7056) / 44100
        wave = 4500 * np.sin(2 * np.pi * hz * t) * np.exp(-24 * t)
        sounds.append(
            pg.sndarray.make_sound(np.column_stack([wave, wave]).astype("int16"))
        )
    return sounds


@dataclass
class Drop:
    x: int
    y: float
    speed: float
    danger: bool


class Round:
    def __init__(self):
        self.x = W / 2
        self.remaining = 60.0
        self.score = self.combo = 0
        self.lives = 3
        self.spawn = 0.0
        self.drops = []
        self.effects = []
        self.invincible = 0.0

    def step(self, dt):
        self.remaining = max(0, self.remaining - dt)
        self.invincible = max(0, self.invincible - dt)
        level = 1 - self.remaining / 60
        self.spawn -= dt
        if self.spawn <= 0 and self.remaining > 1.4:
            self.spawn = 0.78 - 0.38 * level
            self.drops.append(
                Drop(
                    random.randrange(58, W - 58),
                    -25,
                    205 + 145 * level,
                    level > 0.04 and random.random() < 0.18 + 0.14 * level,
                )
            )
        self.effects = [
            (x, y - 50 * dt, msg, color, ttl - dt)
            for x, y, msg, color, ttl in self.effects
            if ttl > dt
        ]
        for item in self.drops[:]:
            item.y += dt * item.speed
            if 412 <= item.y <= 465 and abs(self.x - item.x) < 55:
                self.drops.remove(item)
                if item.danger:
                    if self.invincible > 0:
                        continue
                    self.lives -= 1
                    self.combo = 0
                    self.invincible = 1.0
                    self.effects.append((item.x, 395, "-1", PINK, 0.7))
                    if self.lives == 0:
                        break
                else:
                    self.combo += 1
                    points = 10 * min(5, 1 + (self.combo - 1) // 3)
                    self.score += points
                    self.effects.append((item.x, 395, f"+{points}", GOLD, 0.7))
            elif item.y > 490:
                self.drops.remove(item)
                if not item.danger:
                    self.combo = 0
        return self.lives == 0 or not self.remaining


class Game:
    def __init__(self):
        self.screen = pg.display.set_mode((W, H), pg.SCALED)
        pg.display.set_caption("LUNA CATCH  /  RealSense")
        self.bg = scene()
        self.sounds = tones()
        self.camera = None
        self.best = 0
        self.time = 0.0
        self.hand = False
        self.manual_pause = False
        self.reset()
        self.draw()
        pg.event.pump()
        self.connect()

    def reset(self):
        self.round = Round()
        self.state = "ready"
        self.retry_after = 0.0
        self.hold = 0.0
        self.manual_pause = False

    def connect(self):
        if self.camera is None:
            try:
                self.camera = DepthCamera()
            except RuntimeError:
                self.hand = False
                return
        self.hand = True
        self.tracker = HandTracker()
        self.target = None
        self.lost = 0.0
        self.hold = 0.0
        self.last_frame = self.time
        self.last_seen = -1.0

    def close(self):
        if self.camera:
            self.camera.close()
            self.camera = None

    def key(self, k):
        if k == pg.K_c:
            self.connect()
        if k == pg.K_r:
            self.reset()
        if k == pg.K_p and self.state == "playing":
            self.manual_pause = not self.manual_pause
        if k in (pg.K_SPACE, pg.K_LEFT, pg.K_RIGHT):
            self.hand = False
            if k == pg.K_SPACE and self.state != "playing":
                self.reset()
                self.state = "playing"

    def update(self, dt):
        self.time += dt
        if self.hand:
            try:
                depth = self.camera.read()
                if depth is not None:
                    self.last_frame = self.time
                    self.target = self.tracker.update(depth)
                    if self.target is not None:
                        self.last_seen = self.time
                        target = 52 + (W - 104) * self.target
                        self.round.x += (target - self.round.x) * min(
                            1, 0.48 + abs(target - self.round.x) / 850
                        )
                if self.time - self.last_frame > 3:
                    raise RuntimeError("camera timeout")
            except RuntimeError:
                self.close()
                self.hand = False
                self.manual_pause = self.state == "playing"
                return
            self.lost = self.time - self.last_seen
            if self.state != "playing":
                self.hold = (
                    self.hold + dt
                    if self.time >= self.retry_after
                    and self.lost < 0.15
                    and abs(self.round.x - W / 2) < 105
                    else 0.0
                )
                if self.hold >= 1.2:
                    self.reset()
                    self.state = "playing"
                return
            if self.lost > 0.45:
                return
        else:
            keys = pg.key.get_pressed()
            self.round.x = max(
                52,
                min(
                    W - 52,
                    self.round.x + dt * 560 * (keys[pg.K_RIGHT] - keys[pg.K_LEFT]),
                ),
            )
        if self.state != "playing" or self.manual_pause:
            return
        score, lives = self.round.score, self.round.lives
        finished = self.round.step(dt)
        if self.sounds:
            if lives > self.round.lives:
                self.sounds[0].play()
            elif score < self.round.score:
                self.sounds[min(5, 1 + (self.round.combo - 1) // 3)].play()
        if finished:
            self.state = "over"
            self.best = max(self.best, self.round.score)
            self.hold = 0.0
            self.retry_after = self.time + 2

    def draw(self):
        dst = self.screen
        r = self.round
        dst.blit(self.bg, (0, 0))
        for i in range(21):
            x, y = (i * 137 + 29) % W, 80 + (i * 83) % 300
            radius = round(2 + math.sin(self.time * 2 + i) * 2)
            pg.draw.line(dst, WHITE, (x - radius, y), (x + radius, y))
            pg.draw.line(dst, WHITE, (x, y - radius), (x, y + radius))
        if self.state == "playing":
            for item in r.drops:
                star(dst, item.x, item.y, 20, item.danger)
            for x, y, msg, color, _ in r.effects:
                text(dst, msg, x, y, 28, color)
            if r.combo >= 2:
                text(dst, f"{r.combo} COMBO", 480, 92, 24, GOLD)
        if not r.invincible or int(self.time * 12) % 2:
            ship(dst, int(r.x), self.time)
        pg.draw.rect(dst, INK, (0, 0, W, 60))
        text(dst, "SCORE", 24, 30, 17, MINT, "midleft")
        text(dst, f"{r.score:05}", 96, 30, 30, WHITE, "midleft")
        text(dst, f"BEST   {self.best:05}", 222, 31, 18, SOFT, "midleft")
        text(
            dst,
            f"00 : {math.ceil(r.remaining):02}" if r.remaining <= 59 else "01 : 00",
            480,
            30,
            28,
        )
        text(dst, "LIFE", 783, 30, 17, SOFT)
        for i in range(3):
            x = 835 + i * 39
            col = PINK if i < r.lives else "#434364"
            pg.draw.circle(dst, col, (x - 5, 27), 7)
            pg.draw.circle(dst, col, (x + 5, 27), 7)
            pg.draw.polygon(dst, col, [(x - 12, 28), (x + 12, 28), (x, 41)])
        pg.draw.rect(dst, MINT, (0, 60, W * r.remaining / 60, 3))
        if self.state != "playing":
            self.title()
        elif self.manual_pause or (self.hand and self.lost > 0.45):
            pg.draw.rect(dst, INK, (175, 195, 610, 120), border_radius=20)
            text(dst, "PAUSED", 480, 231, 32, GOLD)
            text(
                dst,
                "P で再開"
                if self.manual_pause
                else "手をもう一度カメラにかざしてください",
                480,
                276,
                19,
            )
        self.footer()
        pg.display.flip()

    def title(self):
        dst = self.screen
        over = self.state == "over"
        heading = (
            "TIME UP"
            if over and self.round.lives
            else "GAME OVER"
            if over
            else "LUNA CATCH"
        )
        text(dst, heading, 480, 168, 86, INK)
        text(dst, heading, 480, 162, 86, GOLD if over else WHITE)
        if over:
            text(
                dst,
                f"SCORE    {self.round.score:05}     /     BEST    {self.best:05}",
                480,
                234,
                27,
                GOLD,
            )
        else:
            star(dst, 286, 233)
            text(dst, "星をキャッチ", 380, 232, 20)
            star(dst, 534, 233, 19, True)
            text(dst, "トゲをよける", 630, 232, 20)
        pg.draw.rect(dst, INK, (288, 287, 384, 66), border_radius=14)
        if self.hand:
            msg = "手を中央で止めて" + ("もう一度" if over else "スタート")
            if self.tracker.background is None:
                msg = "背景を測定中…"
            text(dst, msg, 480, 317, 19, MINT)
            pg.draw.rect(dst, MINT, (310, 342, int(340 * self.hold / 1.2), 4))
            for x in (375, 585):
                pg.draw.line(dst, MINT, (x, 407), (x, 472), 2)
        else:
            text(
                dst, "SPACE   /   " + ("RETRY" if over else "START"), 480, 320, 26, MINT
            )

    def footer(self):
        dst = self.screen
        pg.draw.rect(dst, INK, (0, 500, W, 100))
        if self.hand:
            preview = np.full((120, 160, 3), (35, 39, 77), np.uint8)
            preview[self.tracker.mask != 0] = (64, 181, 171)
            tile = pg.surfarray.make_surface(preview.swapaxes(0, 1))
            if self.tracker.point is not None:
                pg.draw.circle(tile, WHITE, self.tracker.point, 6, 2)
            dst.blit(pg.transform.scale(tile, (112, 84)), (18, 508))
            label = "手を左右に動かして操作   /   目安 40〜90 cm"
            if self.tracker.background is None:
                label = "背景を測定中です。手を画面から外してください"
            elif self.lost > 0.45:
                label = "カメラの前に手を出してください   /   目安 40〜90 cm"
            text(dst, label, 150, 533, 16, MINT, "midleft")
            text(
                dst,
                "C  背景を再測定     /     ← →  キーボードに切替",
                150,
                570,
                14,
                SOFT,
                "midleft",
            )
        else:
            text(
                dst,
                "←  →   左右に移動     /     C   カメラに接続",
                26,
                531,
                18,
                MINT,
                "midleft",
            )
            text(
                dst,
                "3Dスキャンを閉じてから C を押してください"
                if not self.camera
                else "キーボードで操作中",
                26,
                569,
                15,
                SOFT,
                "midleft",
            )
        text(
            dst,
            "P  一時停止     R  タイトル     Esc  終了",
            933,
            550,
            15,
            WHITE,
            "midright",
        )


def main():
    pg.display.init()
    pg.font.init()
    game = Game()
    clock = pg.time.Clock()
    try:
        while True:
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    return
                if e.type == pg.KEYDOWN:
                    game.key(e.key)
                if e.type == pg.WINDOWFOCUSLOST and game.state == "playing":
                    game.manual_pause = True
            game.update(min(clock.tick(60) / 1000, 0.05))
            game.draw()
    finally:
        game.close()
        pg.quit()


if __name__ == "__main__":
    main()
