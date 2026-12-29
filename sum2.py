"""課題2の集計。"""
import json, statistics as st
from common import ROOT
D = [json.load(open(ROOT / "results" / f"task2_split{k}.json")) for k in (1, 2, 3)]
for run in ["SFT", "0.5", "1.0", "1.5"]:
    print("==", run)
    for p in ["train", "one", "both"]:
        e = [d["runs"][run]["eval"][p] for d in D]; n = len(e[0])
        acc = [100 * sum(q["ok"] for q in x) / n for x in e]
        print("  ", p, n, "ok", [sum(q["ok"] for q in x) for x in e], f"{st.mean(acc):.1f}±{st.stdev(acc):.1f}", "reward", [sum(q["reward"] for q in x) for x in e],
              "p", [round(st.mean(q["p"] for q in x), 3) for x in e])
    if run != "SFT":
        for d in D:
            L = d["runs"][run]["log"]; f = lambda k, s: round(st.mean(x[k] for x in s), 3)
            print("   first20/last20 reward", f("reward", L[:20]), f("reward", L[-20:]), "exact", f("exact", L[:20]), f("exact", L[-20:]), "same", f("same", L[:20]), f("same", L[-20:]),
                  "gamed", sum(len(x["gamed"]) for x in L), "/", len(L) * 216, "sec", round(d["runs"][run]["sec"]), L[-1]["gamed"][:3])
for k, d in enumerate(D, 1):
    print("split", k, d["sft_data"], round(d["sft_sec"]), "one", d["split"]["one"], "both", d["split"]["both"][:])
    for p in ("one", "both"):
        for i, q in enumerate(d["runs"]["SFT"]["eval"][p]):
            g = [d["runs"][t]["eval"][p][i]["out"] for t in ("0.5", "1.0", "1.5")]
            print("   ", p, f"{q['a']}+{q['b']}", q["out"], "->", g)
