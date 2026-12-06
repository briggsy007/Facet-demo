"""Render Lab Notebook entry 0, "Check our Opus claim on your laptop".

    python video/render.py

One command rebuilds everything in video/out: entry0.mp4, entry0.srt and one
PNG still per scene in stills/. It needs Pillow and ffmpeg on PATH, and the
three font files in video/fonts (checked against the sha256 pinned below).

Scene 2 is a replay of the real run: it reads massive/runs/local-predictions.jsonl
in run order and scores each command with massive/score.py's own functions.
Every other number is a published figure from the essay of 2026-11-23, kept in
PUBLISHED below with where it comes from. The script stops if the scorer's
totals for the run log differ from the rerun numbers the repo states.

Rendering is deterministic: the same inputs give the same frames.
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "out"
STILLS = OUT / "stills"
FONTS = HERE / "fonts"

W, H, FPS = 1280, 720, 30
SS = 2                 # draw at twice the size, then scale down: smooth edges
SAFE = 40              # nothing closer than this to the frame edge
MIN_PX = 22            # smallest font size used anywhere (the floor is 20)
FADE = 8               # frames of cross-fade at each cut

BG, PANEL = "#0d0d0d", "#171717"
WHITE, GREY = "#ffffff", "#b9b9b9"
RULE = "#2f2f2f"       # white at 14% over the background
TRACK_BG = "#202020"   # white at 8% over the background
TRACK_PANEL = "#2a2a2a"  # white at 8% over a panel
BLUE, ORANGE = "#2f6bff", "#ff7a3d"

FONT_FILES = {
    # file, sha256. From github.com/google/fonts at commit 4662aa00aa3c (ofl/...).
    "fraunces": ("fraunces/Fraunces-VF.ttf",
                 "177ff6c0f14e5550a3c624247cd1189611d4eb65d000b14944c63d967958abbb"),
    "geist": ("geist/Geist-VF.ttf",
              "73894e0448cae90a92b6c2f8732b7bb9acb7b94c418bff559dad4a18e1de9659"),
    "mono": ("geistmono/GeistMono-VF.ttf",
             "d00e590b8eb3a59acc329b2d044fd143ae935090b7da33199ebee27cc7de8196"),
}

# Published result, from the essay of 2026-11-23,
# https://halfspacelabs.com/writing/we-gave-facet-a-dataset-and-walked-away
SCORED = 2970          # 2,974 test commands less 4 repeats
PUBLISHED = {
    "facet": {"full": 2081, "intent": 2636, "slots": 2274, "per_1000": "$0.03"},
    "opus": {"full": 1932, "intent": 2644, "slots": 2117, "per_1000": "$14.94"},
    "haiku": {"full": 1522, "intent": 2546, "slots": 1741, "per_1000": "$0.55"},
}
TOLERANCE = 25         # commands, written into the plan before the rerun
# The rerun as massive/README.md states it; render.py recomputes these from the
# run log with massive/score.py and stops if they differ.
RERUN_STATED = {"full": 2073, "intent": 2632, "slots": 2267}

# Timeline, in frames.
# The replay's zero state and its final numbers each hold 2.2 s, so every
# number that stands still is on screen for at least 2 s, fade included.
REPLAY_PRE, REPLAY, REPLAY_HOLD = 66, 14 * FPS, 66
S1, S2, S3, S4, S5 = 6 * FPS, REPLAY_PRE + REPLAY + REPLAY_HOLD, 6 * FPS, 5 * FPS, int(5.5 * FPS)
CUE_MIN = FPS          # a caption cue stays up at least 1 s where the scene allows
FEED_STEP, FEED_ROWS = 15, 5   # a new feed row every half second, 5 rows shown


# ---------------------------------------------------------------- inputs

def load_score_module():
    spec = importlib.util.spec_from_file_location("massive_score", REPO / "massive" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_run():
    """The run log in order, each command scored with score.py's own functions."""
    score = load_score_module()
    data = REPO / "massive" / "data"
    preds_path = REPO / "massive" / "runs" / "local-predictions.jsonl"
    refs = score.read_jsonl(data / "test.jsonl")
    with open(data / "dropped_test_ids.json", encoding="utf-8") as f:
        dropped = [d["id"] for d in json.load(f)["dropped"]]
    preds, bad, repeated = score.read_predictions(preds_path)
    totals = score.score(refs, preds, dropped)
    if bad or repeated or totals["missing"] or totals["rows"] != SCORED:
        sys.exit(f"run log is not one clean answer per scored command: {totals}")
    for k, v in RERUN_STATED.items():
        if totals[k] != v:
            sys.exit(f"score.py gives {k} {totals[k]}, the repo states {v}")

    by_id = {r["id"]: r for r in refs}
    rows, elapsed = [], 0.0
    for line in score.read_jsonl(preds_path):
        ref = by_id[line["id"]]
        elapsed += float(line["seconds"])
        right = score.score_row(ref["output"], line["output"])["full"]
        rows.append({"input": ref["input"], "right": right, "t": elapsed})
    if sum(r["right"] for r in rows) != totals["full"]:
        sys.exit("replay count differs from score.py's total")
    return rows, totals


def check_fonts():
    for name, (rel, sha) in FONT_FILES.items():
        p = FONTS / rel
        if not p.is_file():
            sys.exit(f"missing font {p.relative_to(REPO)}; see video/README.md")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != sha:
            sys.exit(f"{p.relative_to(REPO)} has sha256 {got}, expected {sha}")


_fonts = {}


def font(face, size, weight=400):
    """A font at size (in 1x pixels) and weight, drawn at SS times that."""
    key = (face, size, weight)
    if key not in _fonts:
        f = ImageFont.truetype(str(FONTS / FONT_FILES[face][0]), size * SS)
        if face == "fraunces":   # axes: optical size, weight, softness, wonky
            f.set_variation_by_axes([min(max(size, 9), 144), weight, 0, 0])
        else:
            f.set_variation_by_axes([weight])
        _fonts[key] = (f, size)
    return _fonts[key]


# ---------------------------------------------------------------- drawing

class Overflow(Exception):
    pass


class Frame:
    """One frame, drawn at SS times its size. Coordinates are 1x pixels.

    Every text call checks the text sits inside the safe area and inside the
    box it belongs to, so a layout change that overflows stops the render.
    cap collects the words on screen, in reading order, for the caption file.
    """

    def __init__(self):
        self.im = Image.new("RGB", (W * SS, H * SS), BG)
        self.d = ImageDraw.Draw(self.im)
        self.cap = []

    def _s(self, *v):
        return [round(x * SS) for x in v]

    def rect(self, x0, y0, x1, y1, fill, r=0, outline=None, width=0):
        self.d.rounded_rectangle(self._s(x0, y0, x1, y1), radius=r * SS, fill=fill,
                                 outline=outline, width=width * SS)

    def line(self, x0, y0, x1, y1, fill, width=1):
        self.d.line(self._s(x0, y0, x1, y1), fill=fill, width=max(1, round(width * SS)))

    def poly(self, pts, fill, width):
        self.d.line([tuple(self._s(x, y)) for x, y in pts], fill=fill,
                    width=round(width * SS), joint="curve")

    def marker(self, kind, cx, cy, size, fill):
        h = size / 2
        if kind == "circle":
            self.d.ellipse(self._s(cx - h, cy - h, cx + h, cy + h), fill=fill)
        elif kind == "diamond":
            pts = [(cx, cy - h), (cx + h, cy), (cx, cy + h), (cx - h, cy)]
            self.d.polygon([tuple(self._s(*p)) for p in pts], fill=fill)
        else:
            pts = [(cx, cy - h), (cx + h, cy + h * 0.9), (cx - h, cy + h * 0.9)]
            self.d.polygon([tuple(self._s(*p)) for p in pts], fill=fill)

    def measure(self, s, f):
        fnt, _ = f
        x0, _, x1, _ = self.d.textbbox((0, 0), s, font=fnt, anchor="la")
        return (x1 - x0) / SS

    def text(self, x, y, s, f, fill=WHITE, anchor="la", box=None, cap=True):
        fnt, size = f
        if size < MIN_PX:
            raise Overflow(f"{size}px is under the {MIN_PX}px floor: {s!r}")
        bx = [v / SS for v in self.d.textbbox((x * SS, y * SS), s, font=fnt, anchor=anchor)]
        lim = (SAFE, SAFE, W - SAFE, H - SAFE)
        if bx[0] < lim[0] or bx[1] < lim[1] or bx[2] > lim[2] or bx[3] > lim[3]:
            raise Overflow(f"outside the safe area {bx}: {s!r}")
        if box and (bx[0] < box[0] or bx[1] < box[1] or bx[2] > box[2] or bx[3] > box[3]):
            raise Overflow(f"outside its panel {box}, at {bx}: {s!r}")
        self.d.text((x * SS, y * SS), s, font=fnt, fill=fill, anchor=anchor)
        if cap:
            self.cap.append(s)
        return bx

    def para(self, x, y, s, f, width, lead, fill=WHITE, box=None):
        """Wrapped text, breaking at each newline too; returns the y below it.

        Captioned once, as one line.
        """
        lines = []
        for part in s.split("\n"):
            cur = ""
            for w in part.split():
                t = (cur + " " + w).strip()
                if cur and self.measure(t, f) > width:
                    lines.append(cur)
                    cur = w
                else:
                    cur = t
            lines.append(cur)
        for i, ln in enumerate(lines):
            self.text(x, y + i * lead, ln, f, fill, box=box, cap=False)
        self.cap.append(" ".join(s.split()))
        return y + len(lines) * lead

    def fit(self, s, f, width):
        """s, shortened with an ellipsis until it fits width."""
        if self.measure(s, f) <= width:
            return s
        while s and self.measure(s + "…", f) > width:
            s = s[:-1]
        return s.rstrip() + "…"

    def done(self):
        return self.im.resize((W, H), Image.LANCZOS)


def fmt(n):
    return f"{n:,}"


def header(fr, label, cap=False):
    """The series line and the wordmark; captioned only where cap is set."""
    fr.text(56, 44, label, font("mono", 22), GREY, cap=cap)
    fr.text(W - 56, 38, "Facet", font("fraunces", 32, 600), WHITE, anchor="ra", cap=False)


SERIES = "LAB NOTEBOOK · ENTRY 0 · CHECK OUR OPUS CLAIM ON YOUR LAPTOP"
CONDITION = ("MASSIVE 1.1 en-US. Facet fine-tuned on about 10,900 labelled rows;\n"
             "Claude Opus 5.5 and Claude Haiku 5.5 with no examples.")
NOT_AFFILIATED = "Not affiliated with or endorsed by Anthropic or Amazon."
PRICE_BASIS = ("Cost per 1,000 fully right: Claude at OpenRouter's prices, "
               "Facet at its published rates, calls only.")


def bar_rows(fr, y0, rows, row_h, metric_label, unit, cost, first="MODEL"):
    """A table of bars on one scale of 2,970: name, bar, count, (cost).

    Captioned one line a row: name, sub, count and unit, cost.
    """
    name_x, bar_x0 = 56, 386
    cost_r = W - 56
    count_r = cost_r - 230 if cost else cost_r
    bar_x1 = count_r - 150
    lab = font("mono", 22)
    fr.text(name_x, y0, first, lab, GREY, cap=False)
    fr.text(bar_x0, y0, metric_label, lab, GREY, cap=False)
    fr.text(count_r, y0, "COUNT", lab, GREY, anchor="ra", cap=False)
    if cost:
        fr.text(cost_r, y0, "PER 1,000 RIGHT", lab, GREY, anchor="ra", cap=False)
    y = y0 + 36
    for i, r in enumerate(rows):
        fr.line(56, y, W - 56, y, RULE)
        cy = y + row_h / 2
        fr.marker(r["marker"], name_x + 11, cy, 22, r["color"])
        fr.text(name_x + 36, cy - 30, r["name"], font("geist", 28, 600), box=(56, y, bar_x0 - 16, y + row_h),
                cap=False)
        fr.text(name_x + 36, cy + 6, r["sub"], font("mono", 22), GREY, box=(56, y, bar_x0 - 16, y + row_h),
                cap=False)
        fr.rect(bar_x0, cy - 10, bar_x1, cy + 10, TRACK_BG, r=4)
        bw = (bar_x1 - bar_x0) * r["value"] / SCORED
        if r.get("hollow"):
            fr.rect(bar_x0, cy - 10, bar_x0 + bw, cy + 10, "#1a2a52", r=4, outline=r["color"], width=2)
        else:
            fr.rect(bar_x0, cy - 10, bar_x0 + bw, cy + 10, r["color"], r=4)
        fr.text(count_r, cy, fmt(r["value"]), font("mono", 34, 500), anchor="rm", cap=False)
        line = f"{r['name']}, {r['sub']}: {fmt(r['value'])} {unit}"
        if cost:
            fr.text(cost_r, cy, r["cost"], font("mono", 34, 500), anchor="rm", cap=False)
            line += f", {r['cost']} per 1,000 right"
        fr.cap.append(line)
        y += row_h
    fr.line(56, y, W - 56, y, RULE)
    return y


FACET = {"name": "Facet", "marker": "circle", "color": BLUE, "sub": "Qwen3.5 0.8B, bf16"}
OPUS = {"name": "Claude Opus 5.5", "marker": "diamond", "color": ORANGE, "sub": "no examples"}
HAIKU = {"name": "Claude Haiku 5.5", "marker": "triangle", "color": GREY, "sub": "no examples"}


# ---------------------------------------------------------------- scenes

def scene1():
    fr = Frame()
    header(fr, SERIES, cap=True)
    fr.text(56, 86, "Voice commands to intent and slots", font("fraunces", 52, 500))
    fr.para(56, 158, CONDITION, font("geist", 24), W - 112, 32, GREY)
    rows = [dict(FACET, value=PUBLISHED["facet"]["full"], cost=PUBLISHED["facet"]["per_1000"]),
            dict(OPUS, value=PUBLISHED["opus"]["full"], cost=PUBLISHED["opus"]["per_1000"]),
            dict(HAIKU, value=PUBLISHED["haiku"]["full"], cost=PUBLISHED["haiku"]["per_1000"])]
    y = bar_rows(fr, 244, rows, 84, "FULLY RIGHT, OF 2,970", "fully right of 2,970",
                 cost=True)
    g = font("geist", 22)
    fr.text(56, y + 24, "Published result, 2026-11-23, measured in bf16. Fully right means the "
            "intent and every slot match.", font("geist", 22, 500))
    fr.text(56, y + 58, PRICE_BASIS, g, GREY)
    fr.text(56, y + 92, NOT_AFFILIATED, g, GREY)
    return fr


def scene2(rows, k):
    """Frame k of the replay scene: 0 <= k < S2."""
    fr = Frame()
    header(fr, SERIES)
    total_t = rows[-1]["t"]
    j = k - REPLAY_PRE
    if j < 0:
        n = 0
    elif j >= REPLAY - 1:
        n = len(rows)
    else:
        t = (j + 1) / REPLAY * total_t
        n = sum(1 for r in rows if r["t"] <= t + 1e-9)
    right = sum(r["right"] for r in rows[:n])
    clock = rows[n - 1]["t"] if n else 0.0

    # Left panel: the count, its curve, the progress bar and the feed.
    L = (56, 92, 776, 676)
    ix0, ix1 = L[0] + 28, L[2] - 28
    fr.rect(*L, PANEL, r=12)
    lab = font("mono", 22)
    fr.text(ix0, L[1] + 26, "FULLY RIGHT", lab, GREY, box=L, cap=False)
    fr.text(ix0, L[1] + 58, fmt(right), font("mono", 76, 500), box=L, cap=False)
    fr.text(ix0, L[1] + 146, "counted by massive/score.py", font("geist", 22), GREY, box=L, cap=False)

    # Curve: fully right against commands scored, both on a scale of 2,970.
    # The axes carry names only: a "2,970" tick above "RIGHT" read as
    # "2,970 right", a number the run never had.
    cx0, cy0, cx1, cy1 = 476, L[1] + 30, ix1, L[1] + 160
    fr.line(cx0, cy1, cx1, cy1, RULE, 1.5)
    fr.line(cx0, cy0, cx0, cy1, RULE, 1.5)
    fr.text(cx0 - 8, cy0, "RIGHT", lab, GREY, anchor="ra", box=L, cap=False)
    fr.text(cx1, cy1 + 8, "SCORED", lab, GREY, anchor="ra", box=L, cap=False)
    if n:
        step = max(1, n // 120)
        pts, acc = [(cx0, cy1)], 0
        for i, r in enumerate(rows[:n], 1):
            acc += r["right"]
            if i % step == 0 or i == n:
                pts.append((cx0 + (cx1 - cx0) * i / SCORED, cy1 - (cy1 - cy0) * acc / SCORED))
        fr.poly(pts, BLUE, 3)

    # Progress bar.
    py = L[1] + 206
    fr.text(ix0, py, "COMMANDS SCORED", lab, GREY, box=L, cap=False)
    fr.text(ix1, py, f"{fmt(n)} of {fmt(SCORED)}", font("mono", 22, 500), anchor="ra", box=L, cap=False)
    fr.rect(ix0, py + 36, ix1, py + 52, TRACK_PANEL, r=4)
    if n:
        fr.rect(ix0, py + 36, ix0 + (ix1 - ix0) * n / SCORED, py + 52, BLUE, r=4)
    fr.text(ix0, py + 68, "Right means the intent and every slot match.", font("geist", 22), GREY, box=L,
            cap=False)

    # Feed: the command being scored, sampled every half second, newest first.
    fy = py + 112
    fr.text(ix0, fy, "LATEST COMMANDS", lab, GREY, box=L, cap=False)
    feed = []
    if j >= 0:
        last = min(j, REPLAY - 1)
        for s in range(last - last % FEED_STEP, -1, -FEED_STEP):
            t = (s + 1) / REPLAY * total_t
            m = sum(1 for r in rows if r["t"] <= t + 1e-9)
            if m and (not feed or feed[-1] != m - 1):
                feed.append(m - 1)
            if len(feed) == FEED_ROWS:
                break
    for i, idx in enumerate(feed):
        r = rows[idx]
        ry = fy + 38 + i * 40
        word = "RIGHT" if r["right"] else "WRONG"
        fr.text(ix0, ry + 2, word, font("mono", 22, 500), WHITE if r["right"] else GREY, box=L, cap=False)
        g = font("geist", 24)
        cmd = fr.fit(r["input"], g, ix1 - (ix0 + 96))
        fr.text(ix0 + 96, ry, cmd, g, WHITE if r["right"] else GREY, box=L, cap=False)
        fr.cap.append(f"{word.capitalize()}: {r['input']}")

    # Right column: what this is and the clock.
    R = (808, 92, W - 56, 676)
    fr.para(R[0], R[1] + 4, "We ran it again on a laptop.", font("fraunces", 40, 500), R[2] - R[0], 48, box=R)
    y = fr.para(R[0], R[1] + 120, "One pass of the public adapter over the 2,970 test commands.",
                font("geist", 22), R[2] - R[0], 30, GREY, box=R)
    y = fr.para(R[0], y + 12, "Laptop GPU, RTX 3050 with 4 GB. bf16, batches of 8. 2026-12-04.",
                font("geist", 22), R[2] - R[0], 30, GREY, box=R)
    fr.para(R[0], y + 12, "Run with transformers and peft by massive/run_local.py.",
            font("geist", 22), R[2] - R[0], 30, GREY, box=R)
    C = (R[0], R[3] - 168, R[2], R[3])
    fr.rect(*C, PANEL, r=12)
    fr.text(C[0] + 24, C[1] + 20, "CLOCK, FROM THE RUN LOG", lab, GREY, box=C, cap=False)
    mm, ss = divmod(int(clock), 60)
    tm, ts = divmod(int(total_t), 60)
    fr.text(C[0] + 24, C[1] + 54, f"{mm:02d}:{ss:02d}", font("mono", 48, 500), box=C, cap=False)
    fr.text(C[2] - 24, C[1] + 74, f"of {tm:02d}:{ts:02d}", font("mono", 24), GREY, anchor="ra", box=C, cap=False)
    fr.text(C[0] + 24, C[1] + 124, "31 minutes, shown faster", font("geist", 22, 500), box=C,
            cap=False)

    # Captions, in reading order: the right column first, then the panel.
    # cap is what stays on screen while the numbers count up; cap_hold is the
    # final numbers, captioned only while they hold, so no cue shows a number
    # before the screen does. The feed changes every half second, so it is
    # captioned by its label, not row by row.
    head = fr.cap[len(feed):]
    fr.cap = head + [
        f"Fully right, counted by massive/score.py. Commands scored, of {fmt(SCORED)}.",
        "Right means the intent and every slot match.",
        "Latest commands, each marked right or wrong.",
        f"Clock, from the run log, of {tm:02d}:{ts:02d}. 31 minutes, shown faster.",
    ]
    fr.cap_hold = [
        f"Fully right: {fmt(right)}. Commands scored: {fmt(n)} of {fmt(SCORED)}.",
        f"Clock, from the run log: {mm:02d}:{ss:02d} of {tm:02d}:{ts:02d}.",
    ]
    return fr


def scene3(totals):
    fr = Frame()
    header(fr, SERIES)
    fr.text(56, 86, "The rerun beside the published result", font("fraunces", 48, 500))
    rerun = totals["full"]
    pub = PUBLISHED["facet"]["full"]
    rows = [dict(FACET, name="Published", sub="2026-11-23, bf16", value=pub),
            dict(FACET, name="Laptop rerun", sub="2026-12-04, bf16", value=rerun, hollow=True)]
    y = bar_rows(fr, 172, rows, 84, "FACET, FULLY RIGHT, OF 2,970", "fully right of 2,970",
                 cost=False, first="RUN")
    diff = pub - rerun
    inside = abs(diff) <= TOLERANCE
    fr.text(56, y + 26, f"A difference of {diff} commands, "
            + ("inside" if inside else "outside")
            + f" the {TOLERANCE}-command tolerance set before the run.", font("geist", 28, 500))
    P = (56, y + 80, W - 56, y + 80 + 132)
    fr.rect(*P, PANEL, r=12)
    lab, num = font("mono", 22), font("mono", 26, 500)
    cols = [P[0] + 28, P[0] + 420, P[0] + 760]
    fr.text(cols[0], P[1] + 18, "ALSO SCORED", lab, GREY, box=P, cap=False)
    fr.text(cols[1], P[1] + 18, "PUBLISHED", lab, GREY, box=P, cap=False)
    fr.text(cols[2], P[1] + 18, "LAPTOP RERUN", lab, GREY, box=P, cap=False)
    for i, (name, k) in enumerate((("Intent right", "intent"), ("Slots exactly right", "slots"))):
        ry = P[1] + 54 + i * 36
        fr.text(cols[0], ry, name, font("geist", 22), box=P, cap=False)
        fr.text(cols[1], ry, fmt(PUBLISHED["facet"][k]), num, box=P, cap=False)
        fr.text(cols[2], ry, fmt(totals[k]), num, box=P, cap=False)
        fr.cap.append(f"{name}: published {fmt(PUBLISHED['facet'][k])}, laptop rerun {fmt(totals[k])}")
    fr.text(56, P[3] + 22, "Our own scorer and a different runtime, so a small gap either way "
            "was expected.", font("geist", 22), GREY)
    return fr


def scene4():
    fr = Frame()
    header(fr, SERIES)
    fr.text(56, 86, "Where Claude Opus 5.5 led: intent alone", font("fraunces", 48, 500))
    fr.para(56, 152, "Published result, 2026-11-23, MASSIVE 1.1 en-US.\nFacet fine-tuned on about 10,900 "
            "labelled rows; Claude models with no examples.", font("geist", 24), W - 112, 32, GREY)
    rows = [dict(OPUS, value=PUBLISHED["opus"]["intent"]),
            dict(FACET, value=PUBLISHED["facet"]["intent"]),
            dict(HAIKU, value=PUBLISHED["haiku"]["intent"])]
    y = bar_rows(fr, 236, rows, 84, "INTENT RIGHT, OF 2,970", "intent right of 2,970",
                 cost=False)
    gap = PUBLISHED["opus"]["intent"] - PUBLISHED["facet"]["intent"]
    fr.text(56, y + 30, f"The gap is {gap} commands of {fmt(SCORED)}.", font("geist", 30, 500))
    return fr


def scene5():
    fr = Frame()
    header(fr, SERIES)
    y = 100
    for title, url in (("Check it yourself", "github.com/briggsy007/Facet-demo"),
                       ("Join the waitlist today", "halfspacelabs.com/waitlist")):
        P = (56, y, W - 56, y + 150)
        fr.rect(*P, PANEL, r=12)
        fr.text(P[0] + 32, P[1] + 22, title, font("fraunces", 44, 500), box=P, cap=False)
        fr.text(P[0] + 32, P[1] + 92, url, font("mono", 30, 500), box=P, cap=False)
        fr.cap.append(f"{title}: {url}")
        y += 170
    g = font("geist", 22)
    fr.text(56, y + 14, "The data, the scorer, the run log and this video's source are in the repo.", g)
    fr.text(56, y + 50, PRICE_BASIS, g, GREY)
    fr.text(56, y + 86, "Adapter: halfspacelabs/facet-massive-qwen3.5-0.8b, Apache 2.0. "
            "Data: MASSIVE by Amazon, CC BY 4.0.", g, GREY)
    fr.text(56, y + 122, NOT_AFFILIATED, g, GREY)
    return fr


# ---------------------------------------------------------------- output

def srt_time(frame):
    ms = round(frame * 1000 / FPS)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path, scenes):
    """The words of each scene as cues of at most two lines, inside the scene.

    Each cue gets CUE_MIN frames (less only if the scene is too short for
    that), and the rest of the scene is shared out by characters.
    """
    out, n = [], 1
    for start, length, lines in scenes:
        chunks = [lines[i:i + 2] for i in range(0, len(lines), 2)]
        sizes = [sum(len(s) for s in c) for c in chunks]
        floor = min(CUE_MIN, length // len(chunks))
        spare = length - floor * len(chunks)
        total, acc = sum(sizes), 0
        for i, (chunk, size) in enumerate(zip(chunks, sizes)):
            a = start + floor * i + spare * acc // total
            acc += size
            b = start + floor * (i + 1) + spare * acc // total
            out.append(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n" + "\n".join(chunk) + "\n")
            n += 1
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stills-only", action="store_true", help="write the stills and SRT, skip the MP4")
    args = ap.parse_args(argv)

    check_fonts()
    if not args.stills_only and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH")
    rows, totals = load_run()
    print(f"run log: {len(rows)} commands, {totals['full']} fully right, "
          f"{totals['intent']} intent right, {totals['slots']} slots exactly right, "
          f"{rows[-1]['t'] / 60:.1f} minutes")

    s1, s3, s4, s5 = scene1(), scene3(totals), scene4(), scene5()
    statics = {1: s1.done(), 3: s3.done(), 4: s4.done(), 5: s5.done()}
    s2_cache = {}

    def s2_frame(k):
        if k < REPLAY_PRE:
            k = 0
        elif k >= REPLAY_PRE + REPLAY - 1:
            k = REPLAY_PRE + REPLAY - 1
        if k not in s2_cache:
            s2_cache.clear()
            s2_cache[k] = scene2(rows, k).done()
        return s2_cache[k]

    plan = [(1, S1), (2, S2), (3, S3), (4, S4), (5, S5)]
    starts, t = {}, 0
    for sc, length in plan:
        starts[sc] = t
        t += length
    total = t

    def frame_at(sc, k):
        return s2_frame(k) if sc == 2 else statics[sc]

    OUT.mkdir(exist_ok=True)
    STILLS.mkdir(exist_ok=True)
    names = {1: "scene1-result", 2: "scene2-laptop-rerun", 3: "scene3-rerun-vs-published",
             4: "scene4-where-opus-led", 5: "scene5-end-card"}
    for sc, length in plan:
        frame_at(sc, length // 2).save(STILLS / f"{names[sc]}.png", optimize=True)

    final2 = scene2(rows, S2 - 1)
    hold_at = starts[2] + REPLAY_PRE + REPLAY
    caps = [(starts[1], S1, s1.cap),
            (starts[2], REPLAY_PRE + REPLAY, final2.cap), (hold_at, REPLAY_HOLD, final2.cap_hold),
            (starts[3], S3, s3.cap), (starts[4], S4, s4.cap), (starts[5], S5, s5.cap)]
    write_srt(OUT / "entry0.srt", caps)
    print(f"wrote {len(plan)} stills and entry0.srt")
    if args.stills_only:
        return 0

    mp4 = OUT / "entry0.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-f", "lavfi", "-t", f"{total / FPS:.3f}",
           "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "18", "-tune", "stillimage", "-g", str(2 * FPS),
           "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "128k", "-ac", "2",
           "-shortest", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-movflags", "+faststart",
           str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prev_last = None
    for sc, length in plan:
        for k in range(length):
            im = frame_at(sc, k)
            if prev_last is not None and k < FADE:
                im = Image.blend(prev_last, im, (k + 1) / (FADE + 1))
            proc.stdin.write(im.tobytes())
        prev_last = frame_at(sc, length - 1)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {mp4.relative_to(REPO)}: {total} frames, {total / FPS:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
