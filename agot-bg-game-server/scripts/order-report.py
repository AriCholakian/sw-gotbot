#!/usr/bin/env python3
"""Per-bot order/naval/mustering behaviour from eval result files.
Usage: scripts/order-report.py <jsonl glob> [<jsonl glob> ...]   (quote globs)"""
import json, glob, sys, collections

rows = [json.loads(l) for g in sys.argv[1:] for f in glob.glob(g) for l in open(f) if l.strip()]
seats = collections.defaultdict(list)
for r in rows:
    if r.get("finished"):
        for h in r["houses"]:
            seats[h["bot"]].append(h)

def share(hs, kind, cats):
    tot = collections.Counter()
    for h in hs:
        for k, v in h.get("ordersByKind", {}).items():
            if k.startswith(kind + ":"): tot[k.split(":")[1].rstrip("*")] += v
    n = sum(tot.values()) or 1
    return " ".join(f"{c[:3]} {100*tot[c]/n:3.0f}" for c in cats), sum(tot.values())

cats = ["Support", "Raid", "March", "Defense", "ConsolidatePower"]
print("per seat-game. Order mix in % of orders placed on that region type.")
for bot, hs in sorted(seats.items()):
    n = len(hs)
    sea_mix, sea_n = share(hs, "sea", cats)
    port_mix, port_n = share(hs, "port", cats)
    land_raids_nt = sum(h.get("raidsWithoutTarget", 0) for h in hs) / n
    sea_cp = sum(v for h in hs for k, v in h.get("ordersByKind", {}).items() if k.startswith(("sea:Consolidate", "port:Consolidate"))) / n
    star_cp = sum(v for h in hs for k, v in h.get("ordersByKind", {}).items() if k.startswith("land:ConsolidatePower*")) / n
    musters = sum(h.get("starCpMusters", 0) for h in hs) / n
    siege = [sum(h.get("siegeMustered", [0, 0, 0])[i] for h in hs) / n for i in range(3)]
    print(f"\n{bot}  ({n} seat-games)")
    print(f"  sea  ({sea_n/n:4.1f}/game): {sea_mix}")
    print(f"  port ({port_n/n:4.1f}/game): {port_mix}")
    print(f"  useless: raids with no target {land_raids_nt:.2f}/game, CP at sea/port {sea_cp:.2f}/game")
    print(f"  starred CP on land {star_cp:.2f}/game, used to muster {musters:.2f}/game")
    print(f"  siege engines mustered: rounds 1-3 {siege[0]:.2f}, 4-6 {siege[1]:.2f}, 7-10 {siege[2]:.2f}")
