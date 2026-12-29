"""課題2：1つの分割について SFT を1回、その重みから生成温度を変えた GRPO を行う。
使い方: python train2.py <分割番号> [--trial]"""
import json, random, re, sys, time
from itertools import cycle
import torch
import torch.nn.functional as F
from common import *

TEMPS, ITERS, BATCH, GROUP, LR, EPS, MAX_NEW = [0.5, 1.0, 1.5], 120, 27, 8, 7e-6, 0.2, 16


def split(seed):
    """学習用54・片側除外9・両側除外18。条件を満たすまで乱数で引き直す。"""
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(1, 10) for b in range(a + 1, 10)]
    while True:
        rng.shuffle(pairs)
        both = [q for a, b in pairs[:9] for q in ((a, b), (b, a))]
        one = [rng.choice([(a, b), (b, a)]) for a, b in pairs[9:18]]
        held = set(both) | set(one)
        train = [(a, b) for a in range(1, 10) for b in range(1, 10) if (a, b) not in held]
        sums = {}
        for a, b in train:
            sums.setdefault(a + b, set()).add((min(a, b), max(a, b)))
        if ({a for a, _ in train} == {b for _, b in train} == set(range(1, 10))
                and all(sums.get(a + b, set()) - {(min(a, b), max(a, b))} for a, b in held)):
            return dict(train=train, one=sorted(one), both=sorted(both))


def sft(tok, held, seed, iters=500):
    """公式 ch03/03_sft.py と同じ設定。除外した式だけをデータから除く。"""
    torch.manual_seed(seed)
    data = json.load(open(OFFICIAL / "codebot" / "tiny_codes_sft.json"))
    ban = {f"{a}+{b}=" for a, b in held}
    data = [x for x in data if x["instruction"] not in ban]
    xs, ys = [], []
    for x in data:
        p = tok.encode(chat(x["instruction"])); r = tok.encode(x["response"] + "<|endoftext|>")
        ids, lab = (p + r)[:-1][:256], ([-100] * len(p) + r)[1:][:256]
        xs.append(ids + [0] * (256 - len(ids))); ys.append(lab + [-100] * (256 - len(lab)))
    xs, ys = torch.tensor(xs), torch.tensor(ys)
    m = load_model(OFFICIAL / "codebot" / "model_pretrain.pt"); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    order = torch.randperm(len(xs)).split(32)  # 公式の cycle(DataLoader) は1周目の順を繰り返す
    it = cycle(order)
    for _ in range(iters):
        b = next(it); w = int((ys[b] != -100).nonzero()[:, 1].max()) + 1  # 末尾の余白を省く
        logits = m(xs[b, :w].to(DEVICE))
        l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys[b, :w].to(DEVICE).reshape(-1), ignore_index=-100)
        opt.zero_grad(); l.backward(); opt.step()
    return m, len(data), l.item()


def token_probs(m, ids):
    return F.softmax(m(ids)[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def grpo(tok, state, train, temp, seed, iters):
    torch.manual_seed(seed); rng = random.Random(seed)
    m = load_model(OFFICIAL / "codebot" / "model_pretrain.pt"); m.load_state_dict(state); m.train()
    old = load_model(OFFICIAL / "codebot" / "model_pretrain.pt"); old.eval()
    opt = torch.optim.AdamW(m.parameters(), lr=LR); log = []
    order = list(train); rng.shuffle(order)
    it = cycle([order[k:k + BATCH] for k in range(0, len(order), BATCH)])
    for _ in range(iters):
        qs = [q for q in next(it) for _ in range(GROUP)]
        old.load_state_dict(m.state_dict())
        prompts = [chat(f"{a}+{b}=") for a, b in qs]
        texts = [t for t, _ in generate_text(old, tok, prompts, MAX_NEW, temp)]
        rew = torch.tensor([float(last_int(t) == a + b) for t, (a, b) in zip(texts, qs)]).view(-1, GROUP)
        adv = (rew - rew.mean(1, keepdim=True)).view(-1).to(DEVICE)
        enc = [(tok.encode(p), tok.encode(t)) for p, t in zip(prompts, texts)]
        n = max(len(p) + len(t) for p, t in enc)
        ids = torch.tensor([p + t + [0] * (n - len(p) - len(t)) for p, t in enc], device=DEVICE)
        mask = torch.tensor([[0.] * len(p) + [1.] * len(t) + [0.] * (n - len(p) - len(t)) for p, t in enc], device=DEVICE)[:, 1:]
        with torch.no_grad():
            op = token_probs(old, ids)
        for _ in range(2):
            ratio = token_probs(m, ids) / (op + 1e-8); A = adv[:, None]
            l = -(torch.min(ratio * A, ratio.clamp(1 - EPS, 1 + EPS) * A) * mask).sum() / len(ids)
            opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        ok = [exact(a + b, t) for t, (a, b) in zip(texts, qs)]
        flat = rew.view(-1).tolist()
        log.append(dict(reward=sum(flat) / len(flat), exact=sum(ok) / len(ok),
                        same=float(((rew.sum(1) == 0) | (rew.sum(1) == GROUP)).float().mean()),
                        gamed=[(f"{a}+{b}", t) for r, k, t, (a, b) in zip(flat, ok, texts, qs) if r and not k]))
    return m, log


def evaluate(m, tok, sp):
    res = {}
    for part, qs in sp.items():
        g = generate_text(m, tok, [chat(f"{a}+{b}=") for a, b in qs], MAX_NEW, 0)
        res[part] = [dict(a=a, b=b, out=t, ok=exact(a + b, t), reward=last_int(t) == a + b,
                          p=answer_prob(m, tok, chat(f"{a}+{b}="), str(a + b))) for (a, b), (t, _) in zip(qs, g)]
    return res


def main():
    k, trial = int(sys.argv[1]), "--trial" in sys.argv
    tok, sp, t0 = load_tokenizer(), split(1000 + k), time.time()
    m, n, l = sft(tok, sp["one"] + sp["both"], 2000 + k, 20 if trial else 500)
    out = dict(split=sp, sft_data=n, sft_last_loss=l, sft_sec=time.time() - t0, runs={"SFT": dict(eval=evaluate(m, tok, sp))})
    print(f"split{k} SFT {out['sft_sec']:.0f}s", {p: sum(q['ok'] for q in v) for p, v in out["runs"]["SFT"]["eval"].items()}, flush=True)
    state = {a: b.detach().clone() for a, b in m.state_dict().items()}
    for temp in TEMPS:
        t1 = time.time()
        g, log = grpo(tok, state, sp["train"], temp, 3000 + k, 5 if trial else ITERS)
        ev = evaluate(g, tok, sp); out["runs"][str(temp)] = dict(eval=ev, log=log, sec=time.time() - t1)
        print(f"split{k} T={temp} {time.time()-t1:.0f}s", {p: sum(q['ok'] for q in v) for p, v in ev.items()}, flush=True)
    if not trial:
        d = ROOT / "results"; d.mkdir(exist_ok=True)
        json.dump(out, open(d / f"task2_split{k}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
