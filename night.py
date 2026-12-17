"""Procedural pixel-art scenery and sprites for Luna Catch."""

import math
import random
from functools import lru_cache
from pathlib import Path

import pygame as pg

W, H = 960, 600
MINT = "#65f7da"
GOLD = "#ffdc74"
WHITE = "#fff6e2"
PINK = "#ff6486"
INK = "#111333"
SOFT = "#bbbce4"


@lru_cache(None)
def font(size, jp):
    path = Path("C:/Windows/Fonts") / ("meiryob.ttc" if jp else "bahnschrift.ttf")
    return pg.font.Font(path if path.exists() else None, size)


def text(dst, s, x, y, size, color=WHITE, anchor="center"):
    f = font(size, not s.isascii())
    pic = f.render(s, True, color)
    dst.blit(pic, pic.get_rect(**{anchor: (round(x), round(y))}))


def scene():
    rng = random.Random(55)
    bg = pg.Surface((320, 200))
    stops = [
        (0, "#101136"),
        (72, "#393478"),
        (125, "#985596"),
        (154, "#ff9980"),
        (200, "#23285b"),
    ]
    for (y0, c0), (y1, c1) in zip(stops, stops[1:]):
        for y in range(y0, y1):
            pg.draw.line(
                bg, pg.Color(c0).lerp(c1, (y - y0) / (y1 - y0)), (0, y), (320, y)
            )
    for _ in range(180):
        x, y = rng.randrange(320), rng.randrange(128)
        bg.set_at((x, y), rng.choice(["#ada5e6", "#8276bb", "#6056a0"]))
    for radius, color in [
        (30, "#534887"),
        (25, "#71609f"),
        (21, "#ffda9b"),
        (19, "#fff2bb"),
    ]:
        pg.draw.circle(bg, color, (276, 49), radius)
    for x, y, r in [(271, 42, 4), (263, 53, 2), (282, 60, 3)]:
        pg.draw.circle(bg, "#ffe3ac", (x, y), r)
    for x, y in [(214, 60), (270, 53), (14, 78), (88, 103), (196, 118)]:
        for i in range(9):
            pg.draw.rect(
                bg,
                "#ae7cb1",
                (x + rng.randrange(35), y + rng.randrange(5), rng.randrange(5, 24), 2),
            )
    for layer, color in enumerate(["#664184", "#392a69", "#211d4c"]):
        peaks = [(x, rng.randint(95, 133) + layer * 12) for x in range(-10, 350, 22)]
        pg.draw.polygon(bg, color, [(0, 165), *peaks, (320, 165)])
    pg.draw.rect(bg, "#312963", (0, 157, 320, 43))
    for _ in range(360):
        x, y = rng.randrange(320), rng.randrange(157, 200)
        pg.draw.line(
            bg,
            "#ed92ac" if abs(x - 257) < rng.randrange(4, 31) else "#534282",
            (x, y),
            (x + rng.randrange(1, 12), y),
        )
    for side in (0, 319):
        for i in range(62):
            x = abs(side - i)
            y = 152 + i // 3 - rng.randrange(9)
            pg.draw.line(bg, INK, (x, y), (x, 200))
            if i % 6 == 0:
                for j in range(3):
                    top = y - 29 + i // 3 + j * 6
                    pg.draw.polygon(
                        bg,
                        INK,
                        [(x, top), (x - 4 - j, top + 13), (x + 4 + j, top + 13)],
                    )
    return pg.transform.scale(bg, (W, H))


def star(dst, x, y, r=19, hazard=False):
    x, y = round(x), round(y)
    n = 8 if hazard else 5
    for scale, color in [
        (1.18, INK),
        (1, PINK if hazard else "#ff983e"),
        (0.79, "#99275e" if hazard else GOLD),
    ]:
        points = []
        for i in range(2 * n):
            angle = i * math.pi / n
            radius = r * scale * (0.55 if i % 2 else 1)
            points.append((x + math.sin(angle) * radius, y - math.cos(angle) * radius))
        pg.draw.polygon(dst, color, points)
    if hazard:
        for sign in [-1, 1]:
            pg.draw.line(dst, WHITE, (x - 4, y + 4 * sign), (x + 4, y - 4 * sign), 3)
    else:
        for dx in [-4, 3]:
            pg.draw.rect(dst, INK, (x + dx, y - 3, 2, 5))
        pg.draw.line(dst, WHITE, (x - 2, y - r * 0.48), (x + 1, y - r * 0.7), 2)


@lru_cache(None)
def pilot():
    art = [
        "      ##        ##      ",
        "      #o#      #o#      ",
        "      #oo######oo#      ",
        "      #oooooooooo#      ",
        "     #oo#oooooo#oo#     ",
        "     #ow#wwwwww#wo#     ",
        "     #wwwww##wwwww#     ",
        "      #wwwwwwwwww#      ",
        "  ####################  ",
        " #mmmmmmmmmmmmmmmmmmmm# ",
        "#wwwwwwwwwwwwwwwwwwwwww#",
        " #bbbbbbbbbbbbbbbbbbbb# ",
        "  ##ppp##########ppp##  ",
        "    ###          ###    ",
    ]
    colors = {
        "#": INK,
        "o": "#ff9755",
        "w": WHITE,
        "m": MINT,
        "b": "#5579d2",
        "p": PINK,
    }
    sprite = pg.Surface((24, 14), pg.SRCALPHA)
    for y, row in enumerate(art):
        for x, c in enumerate(row):
            if c != " ":
                sprite.set_at((x, y), colors[c])
    return pg.transform.scale(sprite, (96, 56))


def ship(dst, x, t):
    y = 465 + int(3 * math.sin(t * 5))
    for i in (-28, 28):
        length = 12 + int(4 * math.sin(t * 30))
        pg.draw.polygon(
            dst, MINT, [(x + i - 6, y), (x + i + 6, y), (x + i, y + length)]
        )
    dst.blit(pilot(), (x - 48, y - 54))
