"""課題1の集計。"""
import json, statistics as st
from common import ROOT, last_int
R = json.load(open(ROOT / "results" / "task1.json"))["models"]
for n, r in R.items():
    print("==", n, "loss", {k: (round(v[0], 3), v[1]) for k, v in r["loss"].items()})
    for f, q in r["add"].items():
        print("  ", f, sum(x["ok"] for x in q), "/81 last-int", sum(last_int(x["out"]) == x["a"] + x["b"] for x in q), [x["out"][:25] for x in q[9:13]])
    q = r["add"]["2+9="]; print("   p mean", round(st.mean(x["p"] for x in q), 3), "err", [last_int(x["out"]) - x["a"] - x["b"] for x in q if last_int(x["out"]) is not None and not x["ok"]])
    print("   big", sum(x["ok"] for x in r["big"]), [(x["a"], x["b"], x["out"][:12]) for x in r["big"][:12]])
    for k, runs in r["code"].items():
        s = [sum(i["syntax"] for i in u["items"]) for u in runs]; m = [sum(bool(i["match"]) for i in u["items"]) for u in runs]
        print("  ", k, len(runs[0]["items"]), "syntax", s, "match", m, "unended", [sum(not i["ended"] for i in u["items"]) for u in runs])
    for k in ("show_combo", "show_new"):
        print("     ", [(i["head"], i["out"][:40]) for i in r["code"][k][0]["items"][:14]])
