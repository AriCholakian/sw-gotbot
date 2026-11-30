#!/usr/bin/env python3
"""Summarize the variant tournament: each variant alone vs 5 SmartBot and vs 5 SimpleBot.
Usage: scripts/variant-report.py [eval-results-dir]"""
import json, glob, sys, math, statistics as st

D = sys.argv[1] if len(sys.argv) > 1 else "eval-results"
V = ["SmartBot", "Warlord", "Castellan", "Turtle", "Admiral", "Banker", "Courtier", "Raider",
     "Kingslayer", "Landgrabber", "Besieger", "Gambler"]

def load(lineup):
    return [json.loads(l) for f in glob.glob(f"{D}/{lineup}.*.jsonl") for l in open(f) if l.strip()]

def wilson(k, n, z=1.96):
    if n == 0: return (0, 1)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

def seat_stats(rows, cls):
    hs = [h for r in rows if r["finished"] for h in r["houses"] if h["bot"] == cls]
    if not hs: return None
    mix = {}
    for h in hs:
        for k, v in h.get("ordersPlaced", {}).items(): mix[k] = mix.get(k, 0) + v
    tot = sum(mix.values()) or 1
    att = sum(h["attacks"] for h in hs); attw = sum(h["attacksWon"] for h in hs)
    return dict(castles=st.mean(h["victoryPoints"] for h in hs), attacks=att / len(hs),
                attwin=attw / max(1, att), caplost=st.mean(1 if h["capitalLost"] else 0 for h in hs),
                ships=st.mean(h["ships"] for h in hs), units=st.mean(h["units"] for h in hs),
                power=st.mean(h["powerTokens"] for h in hs),
                **{k: 100 * mix.get(k, 0) / tot for k in ["March", "Support", "Defense", "ConsolidatePower", "Raid"]})

print(f"{'bot':12} {'vs 5 SmartBot':>22} {'vs 5 Simple':>12} | castles attacks(won) caplost units ships power | Mar Sup Def CP Raid")
for v in V:
    if v == "SmartBot":
        rows = load("allsmart"); vs = load("onesmart")
        n = sum(r["finished"] for r in rows)
        win_txt = f"{'(self-play ref)':>22}"
    else:
        rows = load(f"variant:{v}"); vs = load(f"variantvssimple:{v}")
        n = len(rows); k = sum(r["winnerBot"] == v for r in rows); lo, hi = wilson(k, n)
        win_txt = f"{100*k/max(1,n):5.1f}% [{100*lo:4.1f}-{100*hi:4.1f}] n={n:3}"
    ks = sum(r["winnerBot"] == v for r in vs)
    s = seat_stats(rows, v)
    if not s: continue
    print(f"{v:12} {win_txt:>22} {100*ks/max(1,len(vs)):6.1f}% n={len(vs):<3}| {s['castles']:5.2f} {s['attacks']:5.1f} ({100*s['attwin']:3.0f}%) "
          f"{100*s['caplost']:5.1f}% {s['units']:5.1f} {s['ships']:4.1f} {s['power']:5.1f} | "
          f"{s['March']:3.0f} {s['Support']:3.0f} {s['Defense']:3.0f} {s['ConsolidatePower']:3.0f} {s['Raid']:3.0f}")
print("\nChance rate for one seat of six: 16.7%. SmartBot row = behaviour in SmartBot-only games.")
