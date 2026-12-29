"""課題1：配布モデル3つを同じ条件で評価し、results/task1.json に全応答を保存する。"""
import json, random, re, time
import torch
import torch.nn.functional as F
from common import *

SEED, OUT = 20261230, ROOT / "results" / "task1.json"
FORMATS = {"2+9=": "{a}+{b}=", "2 + 9 =": "{a} + {b} =", "2+9": "{a}+{b}",
           "What is 2+9?": "What is {a}+{b}?", "add 2 and 9": "add {a} and {b}"}
NEW_WORDS = ("pillow river lantern orange pencil garden rocket silver monkey bridge coffee summer violin "
             "castle engine forest guitar hammer island jacket kitchen lemon mirror needle ocean planet "
             "rabbit saddle tiger umbrella valley winter yellow zebra anchor basket candle dragon eagle feather").split()


def build():
    rng = random.Random(SEED)
    sft = json.load(open(OFFICIAL / "codebot" / "tiny_codes_sft.json"))
    docs = [t.strip() for t in (OFFICIAL / "codebot" / "tiny_codes.txt").read_text().split("<|endoftext|>")]
    own = [t.strip() for t in (ROOT / "own_codes.txt").read_text().split("<|endoftext|>")]
    assert all(syntax_ok(c) for c in own) and not set(own) & set(docs)
    docset_lines = {d.split("\n")[0] for d in docs}
    assert not {c.split("\n")[0] for c in own} & (docset_lines - {"import math", "import random", "import csv", "from datetime import date"})
    multi = [d for d in docs if d.count("\n") >= 2 and len(d) < 350 and syntax_ok(d)]
    shown = {}
    for x in sft:
        m = re.fullmatch(r"(print|show|display|output) ([a-z]+)", x["instruction"])
        if m and printed_text(x["response"]) == m[2]:
            shown[x["instruction"]] = m[2]
    all_ins = {x["instruction"] for x in sft}
    verbs, words = ["print", "show", "display", "output"], sorted(set(shown.values()))
    combos = [f"{v} {w}" for v in verbs for w in words if f"{v} {w}" not in all_ins]
    sft_text = " ".join(x["instruction"] + " " + x["response"] for x in sft).lower()
    assert len(NEW_WORDS) == 40 and not [w for w in NEW_WORDS if re.search(rf"\b{w}\b", sft_text)]
    big = rng.sample([(a, b) for a in range(10, 100) for b in range(1, 10)], 90)
    return {
        "loss_in": rng.sample(docs, 300), "loss_own": own,
        "loss_sft": [(x["instruction"], x["response"]) for x in sft if not re.fullmatch(r"\d\+\d=", x["instruction"])],
        "big": [(a, b) if k % 2 else (b, a) for k, (a, b) in enumerate(big)],
        "cont_in": rng.sample(multi, 60), "cont_own": own,
        "show_learned": rng.sample(sorted(shown), 40), "show_combo": rng.sample(combos, 40),
        "show_new": [f"{verbs[k % 4]} {w}" for k, w in enumerate(NEW_WORDS)],
    }


@torch.no_grad()
def loss(model, tok, pairs):
    """(条件部, 対象部) のうち対象部と終了トークンの平均損失。"""
    model.eval(); total = n = 0
    for p, r in pairs:
        pi = tok.encode(p); ids = (pi + tok.encode(r) + [tok.end_token_id])[:257]
        x = torch.tensor([ids], device=DEVICE)
        l = F.cross_entropy(model(x[:, :-1])[0], x[0, 1:], reduction="none")[max(len(pi) - 1, 0):]
        total += float(l.sum()); n += l.numel()
    return total / n, n


def main():
    tok, d, res, t0 = load_tokenizer(), build(), {}, time.time()
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    for name in ["pretrain", "sft", "grpo"]:
        m = load_model(OFFICIAL / "codebot" / f"model_{name}.pt"); r = res[name] = {}
        torch.manual_seed(SEED)
        r["loss"] = {"TinyCodes": loss(m, tok, [("", c) for c in d["loss_in"]]),
                     "own": loss(m, tok, [("", c) for c in d["loss_own"]]),
                     "SFT": loss(m, tok, [(chat(i), a) for i, a in d["loss_sft"]])}
        r["add"] = {}
        for label, f in FORMATS.items():
            g = generate_text(m, tok, [chat(f.format(a=a, b=b)) for a, b in pairs], 16, 0)
            r["add"][label] = [dict(a=a, b=b, out=o, ok=exact(a + b, o)) for (a, b), (o, _) in zip(pairs, g)]
        for q in r["add"]["2+9="]:
            q["p"] = answer_prob(m, tok, chat(f"{q['a']}+{q['b']}="), str(q["a"] + q["b"]))
        g = generate_text(m, tok, [chat(f"{a}+{b}=") for a, b in d["big"]], 16, 0)
        r["big"] = [dict(a=a, b=b, out=o, ok=exact(a + b, o)) for (a, b), (o, _) in zip(d["big"], g)]
        r["code"] = {}
        for key in ["cont_in", "cont_own", "show_learned", "show_combo", "show_new"]:
            cont = key.startswith("cont"); runs = []
            heads = [c.split("\n")[0] + "\n" for c in d[key]] if cont else d[key]
            for temp, seed in [(0, 0)] + [(1.0, s) for s in range(1, 6)]:
                torch.manual_seed(seed)
                g = generate_text(m, tok, heads if cont else [chat(h) for h in heads], 128, temp)
                runs.append(dict(temp=temp, seed=seed, items=[
                    dict(head=h, out=o, ended=e, syntax=syntax_ok(h + o if cont else o.strip()),
                         match=None if cont else printed_text(o) == h.split()[1])
                    for h, (o, e) in zip(heads, g)]))
            r["code"][key] = runs
        print(name, f"{time.time()-t0:.0f}s", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    json.dump(dict(seed=SEED, data=d, models=res), open(OUT, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
