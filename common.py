"""課題1・2で共用する処理（モデル読込、一括生成、採点）。"""
import ast, re, sys
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "external" / "official"
sys.path.insert(0, str(OFFICIAL))
from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_tokenizer():
    return BPETokenizer.load_from(OFFICIAL / "codebot" / "merge_rules.pkl")


def load_model(path):
    return GPT.load_from(path, device=DEVICE)


def chat(text):
    return f"### Instruction:\n{text}\n\n### Response:\n"


@torch.no_grad()
def generate_ids(model, tok, prompts, max_new, temperature):
    """公式 generate と同じ規則で生成する。トークン長が同じ入力をまとめて処理する。
    戻り値は (生成トークン列, 終了トークンに到達したか) のリスト。"""
    was_training = model.training
    model.eval()
    encoded = [tok.encode(p) for p in prompts]
    groups = defaultdict(list)
    for i, e in enumerate(encoded):
        groups[len(e)].append(i)
    out = [None] * len(prompts)
    for idxs in groups.values():
        ids = torch.tensor([encoded[i] for i in idxs], device=DEVICE)
        n0 = ids.size(1)
        done = torch.zeros(len(idxs), dtype=torch.bool, device=DEVICE)
        for _ in range(max_new):
            logits = model(ids[:, -model.max_context_len:])[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, tok.end_token_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt == tok.end_token_id
            if done.all():
                break
        for i, row in zip(idxs, ids[:, n0:].tolist()):
            if tok.end_token_id in row:
                out[i] = (row[:row.index(tok.end_token_id)], True)
            else:
                out[i] = (row, False)
    model.train(was_training)
    return out


def generate_text(model, tok, prompts, max_new, temperature):
    return [(tok.decode(i), e) for i, e in generate_ids(model, tok, prompts, max_new, temperature)]


@torch.no_grad()
def answer_prob(model, tok, prompt, answer):
    """「answer を出して終了する」確率（温度1）。"""
    model.eval()
    p, a = tok.encode(prompt), tok.encode(answer) + [tok.end_token_id]
    logp = F.log_softmax(model(torch.tensor([p + a], device=DEVICE))[0].float(), -1)
    return float(torch.exp(sum(logp[len(p) - 1 + k, t] for k, t in enumerate(a))))


def exact(answer, response):
    """応答全体（前後の空白を除く）が正解の数字だけなら正答。"""
    return response.strip() == str(answer)


def last_int(response):
    """教科書の報酬関数と同じく、応答に含まれる最後の整数。"""
    m = re.findall(r"-?\d+", response)
    return int(m[-1]) if m else None


def syntax_ok(code):
    """構文解析でき、コメントや空白だけではない。"""
    try:
        return bool(ast.parse(code).body)
    except (SyntaxError, ValueError):
        return False


def printed_text(code):
    """print(定数) 1文だけのコードなら表示される文字列、それ以外は None。実行はしない。"""
    try:
        body = ast.parse(code.strip()).body
    except (SyntaxError, ValueError):
        return None
    if len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call):
        c = body[0].value
        if (isinstance(c.func, ast.Name) and c.func.id == "print" and not c.keywords
                and len(c.args) == 1 and isinstance(c.args[0], ast.Constant)):
            return str(c.args[0].value)
    return None
