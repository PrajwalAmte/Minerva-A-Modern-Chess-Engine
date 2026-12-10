#!/usr/bin/env python3
"""
scripts/spsa.py — tune search constants by self-play (SPSA).

Each iteration nudges every parameter up or down at random, plays the "plus"
set against the "minus" set, and moves the parameters towards the winner.

    python scripts/spsa.py --engine build/minerva --fastchess fastchess \
        --openings openings.epd --iterations 600 --out spsa.json

State is saved after every iteration, so an interrupted run resumes.  The result
is only a candidate: confirm it with an SPRT before changing the defaults.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from pathlib import Path

# name: (start, min, max, perturbation at the final iteration)
PARAMS = {
    "NullMoveR":        (2,     1,   6, 0.6),
    "LMRBase":          (85,    0, 200, 12),
    "LMRDivisor":       (225, 100, 500, 20),
    "FutilityScale":    (104,  30, 250, 10),
    "RazorMargin":      (334, 100, 800, 30),
    "ProbCutMargin":    (142,  50, 500, 25),
    "DeltaMargin":      (166,   0, 600, 25),
    "LMPBase":          (1,     1,  10, 0.8),
    "SEEQuietMargin":   (-25, -200,  0, 10),
    "AspirationWindow": (14,    5, 100, 5),
}
ALPHA, GAMMA = 0.602, 0.101


def play(args, plus: dict, minus: dict) -> float:
    """Score of 'plus' against 'minus' minus 0.5, in [-0.5, 0.5]."""
    def options(values):
        return [f"option.{k}={v}" for k, v in values.items()]

    cmd = [args.fastchess,
           "-engine", f"cmd={args.engine}", "name=plus", *options(plus),
           "-engine", f"cmd={args.engine}", "name=minus", *options(minus),
           "-each", f"tc={args.tc}", "proto=uci",
           "-openings", f"file={args.openings}", "format=epd", "order=random",
           "-games", "2", "-rounds", str(args.pairs), "-repeat",
           "-concurrency", str(args.concurrency), "-recover",
           "-draw", "movenumber=40", "movecount=8", "score=10",
           "-resign", "movecount=4", "score=600",
           "-srand", str(random.randrange(1, 2**31))]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    found = re.findall(r"^Games: (\d+), Wins: \d+, Losses: \d+, Draws: \d+, Points: ([\d.]+)", out, re.M)
    if not found:
        raise RuntimeError("no result from fastchess:\n" + out[-2000:])
    games, points = found[-1]
    return float(points) / float(games) - 0.5


def on_battery() -> bool:
    """True on a Mac running from its battery; False elsewhere."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return False
    return "Battery Power" in out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--fastchess", default="fastchess")
    ap.add_argument("--openings", required=True)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--pairs", type=int, default=6, help="game pairs per iteration")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--tc", default="3+0.03")
    ap.add_argument("--out", type=Path, default=Path("spsa.json"))
    ap.add_argument("--wait-for-power", action="store_true", help="pause while a Mac is on battery")
    args = ap.parse_args()

    if args.out.exists():
        state = json.loads(args.out.read_text())
    else:
        state = {"iteration": 0, "theta": {k: float(v[0]) for k, v in PARAMS.items()}}
    theta = state["theta"]
    stability = 0.1 * args.iterations

    for it in range(state["iteration"], args.iterations):
        while args.wait_for_power and on_battery():
            time.sleep(60)
        plus, minus, delta, c = {}, {}, {}, {}
        for name, (_, lo, hi, c_end) in PARAMS.items():
            c[name] = c_end * args.iterations ** GAMMA / (it + 1) ** GAMMA
            delta[name] = random.choice((-1, 1))
            # random rounding keeps integer parameters unbiased
            for target, sign in ((plus, 1), (minus, -1)):
                value = theta[name] + sign * c[name] * delta[name]
                target[name] = max(lo, min(hi, int(value + random.random()) if value >= 0
                                           else -int(-value + random.random())))

        result = play(args, plus, minus)

        for name, (_, lo, hi, c_end) in PARAMS.items():
            # step sized so a clear win moves a parameter by a fraction of c_end
            a_end = 0.2 * c_end ** 2
            a = a_end * (stability + args.iterations) ** ALPHA / (stability + it + 1) ** ALPHA
            theta[name] += a / c[name] * result * 2 * delta[name]
            theta[name] = max(lo, min(hi, theta[name]))

        state["iteration"] = it + 1
        args.out.write_text(json.dumps(state, indent=1))
        if (it + 1) % 10 == 0:
            print(f"[{it + 1}/{args.iterations}] " +
                  " ".join(f"{k}={theta[k]:.1f}" for k in PARAMS), flush=True)


if __name__ == "__main__":
    main()
