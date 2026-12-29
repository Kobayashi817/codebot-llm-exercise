"""results/ の JSON から図表を作り、課題1・2のHTMLを出力する。"""
import io, json, statistics as st
import matplotlib; matplotlib.use("svg")
import matplotlib.pyplot as plt
from common import ROOT, last_int
plt.rcParams.update({"font.family": "Hiragino Sans", "font.size": 8, "svg.fonttype": "path",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6})
BL, OR, GY = "#1f5f8b", "#c8692b", "#9aa3ab"
R = json.load(open(ROOT / "results/task1.json"))["models"]
D = [json.load(open(ROOT / f"results/task2_split{k}.json")) for k in (1, 2, 3)]
N = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}
CSS = """@page{size:A4;margin:13mm 17mm 12mm}*{box-sizing:border-box}
body{font:9.3pt/1.5 'Hiragino Mincho ProN',serif;color:#111;margin:0;text-align:justify}
.hd{display:flex;justify-content:space-between;font:8.5pt 'Hiragino Sans';border-bottom:.6pt solid #333;padding-bottom:3pt}
h1{font:600 14pt/1.35 'Hiragino Sans';text-align:center;margin:9pt 0 5pt}
h2{font:600 11pt 'Hiragino Sans';margin:10pt 0 3pt;color:#1f3f5b;break-after:avoid}h3{font:600 9.6pt 'Hiragino Sans';margin:6pt 0 2pt;break-after:avoid}
p{margin:0 0 3pt;text-indent:1em}p.n{text-indent:0}
table{border-collapse:collapse;margin:0 auto;width:100%;font-size:8.7pt;line-height:1.5;border-top:1pt solid #222;border-bottom:1pt solid #222;font-variant-numeric:tabular-nums}
th{font:600 8.2pt 'Hiragino Sans';border-bottom:.5pt solid #222;text-align:right;padding:2pt 5pt}td{text-align:right;padding:1.3pt 5pt}
th:first-child,td:first-child,.l{text-align:left!important}tr.s td{border-top:.4pt solid #aaa}
.f{margin:6pt 0 7pt;break-inside:avoid}.c{font:600 8.4pt 'Hiragino Sans';text-align:center;margin:2pt 0;text-indent:0}
.note{margin-top:2pt;font-size:8pt;line-height:1.45;text-indent:0}svg{display:block;margin:0 auto;max-width:100%}
code{font:8.6pt Menlo,monospace}.todo{background:#fff2a8;padding:0 3pt}ul{margin:2pt 0 3pt;padding-left:1.5em}
.g{border:0;width:auto;font-size:7.6pt}.g td,.g th{width:19pt;height:13pt;padding:0;text-align:center!important;border:.6pt solid #fff}
.g .t{background:#dfe9ef}.g .o{background:#f0b98f}.g .b{background:#a63d2f;color:#fff}"""


def svg(fig):
    b = io.StringIO(); fig.savefig(b, format="svg", bbox_inches="tight", pad_inches=.03); plt.close(fig)
    s = b.getvalue(); return s[s.index("<svg"):]


def table(head, rows):
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def fig(cap, body, note="", below=False):
    c = f'<p class="c">{cap}</p>'
    return f'<div class="f">{"" if below else c}{body}{c if below else ""}{f"<p class=note>{note}</p>" if note else ""}</div>'


def page(no, title, body):
    h = (f'<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>{title}</title><style>{CSS}</style>'
         f'<div class="hd"><span>ソフトウェア工学特論　LLM演習　課題{no}</span><span>氏名：<span class="todo">（記入）</span></span></div><h1>{title}</h1>{body}</html>')
    (ROOT / f"report{no}.html").write_text(h)


ms = lambda v, d=1: f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"
pc = lambda k, n: f"{k}（{100*k/n:.1f}%）"

# ---------- 課題1 ----------
ok = lambda m, f: sum(q["ok"] for q in R[m]["add"][f])
tl = table(["モデル", "TinyCodes 300件（学習内）", "自作コード 30件（学習外）", "SFTの応答 1,011件"],
           [[N[m]] + [f"{R[m]['loss'][k][0]:.3f}" for k in ("TinyCodes", "own", "SFT")] for m in N])
F = {"2+9=": "<code>2+9=</code>（学習と同じ）", "2+9": "<code>2+9</code>", "2 + 9 =": "<code>2 + 9 =</code>",
     "What is 2+9?": "<code>What is 2+9?</code>", "add 2 and 9": "<code>add 2 and 9</code>"}
ta = table(["入力の形", "問題数", *N.values()],
           [[F[f], 81] + [pc(ok(m, f), 81) for m in N] for f in F]
           + [["2桁と1桁の和（<code>31+8=</code> など）", 90] + [pc(sum(q["ok"] for q in R[m]["big"]), 90) for m in N]])
P = {m: [q["p"] for q in R[m]["add"]["2+9="]] for m in ("sft", "grpo")}
bins = [0, .05, .2, .4, .6, .8, .95, 1.0001]; lab = ["〜5%", "5〜20", "20〜40", "40〜60", "60〜80", "80〜95", "95%〜"]
H = {m: [sum(a <= p < b for p in P[m]) for a, b in zip(bins, bins[1:])] for m in P}
fg, ax = plt.subplots(figsize=(5.4, 1.3))
for k, (m, c) in enumerate((("sft", GY), ("grpo", BL))):
    for i, v in enumerate(H[m]):
        ax.bar(i + (k - .5) * .38, v, .36, color=c, label=N[m] if not i else None)
        ax.text(i + (k - .5) * .38, v + .8, v, ha="center", fontsize=7)
ax.set_xticks(range(7), lab); ax.set_ylabel("問題数"); ax.set_xlabel("正解を出して終了する確率"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(.12, 1))
f1 = svg(fg)
C = {"show_learned": ("学習した指示", 40), "show_combo": ("動詞と単語の組合せが未学習", 40), "show_new": ("SFTのデータにない単語", 40)}


def runs(m, k, key):
    r = [sum(bool(i[key]) for i in u["items"]) for u in R[m]["code"][k]]
    return f"{r[0]}（{ms(r[1:])}）"


tp = table(["指示（各40件）", "SFT 構文", "SFT 単語一致", "GRPO 構文", "GRPO 単語一致"],
           [[C[k][0]] + [runs(m, k, key) for m in ("sft", "grpo") for key in ("syntax", "match")] for k in C])
tc = table(["1行目を与えて続きを生成", "件数", *N.values()],
           [[n, c] + [runs(m, k, "syntax") for m in N] for k, n, c in (("cont_in", "TinyCodes（学習内）", 60), ("cont_own", "自作コード（学習外）", 30))])
wrongp = max(q["p"] for q in R["grpo"]["add"]["2+9="] if not q["ok"])
print("task1 bins", H, "p mean", {m: st.mean(P[m]) for m in P}, "max wrong p", wrongp)
page(1, "CodeBotの3モデルは何を覚えたのか<br>―入力の形と単語を変えた比較―", f"""
<h2>1　目的と評価条件</h2>
<p>配布されたCodeBotの3モデル（事前学習、SFT、GRPO）を同じ条件で評価した。足し算81問の正答率やコードの構文合格率が高くても、学習した入力をそのまま覚えているだけの可能性がある。そこで、<b>入力の形や単語を学習データから少しずつ離し</b>、どこで正解できなくなるかを調べた。</p>
<p>入力は学習時と同じInstruction／Response形式とし、コードの続きの生成だけは1行目をそのまま与えた。生成は温度0（最も確率の高いトークンを選ぶ）で1回行い、コードは温度1でも5シードで生成した。上限は足し算16トークン、コード128トークンである。課題文の抽出シードは20261230とし、評価方法と予想は実行前に<code>plan.md</code>に記録した。</p>
<h2>2　損失</h2>
{fig("表1　1トークンあたりの損失（交差エントロピー）", tl, "コードは前後の空行を除き、1件ずつ先頭から256トークンまでで計算した。SFTの応答は足し算81件を除き、応答部分だけで計算した。")}
<p>SFTでは応答の損失が3.999から0.024まで下がった一方、TinyCodesの損失は0.554から1.380に上がった。対話の形式を覚える代わりに、元のコードの予測は悪くなっている。GRPOの損失はSFTとほとんど変わらない。自作コードの損失はどのモデルでも高く、学習内との差が大きい。</p>
<h2>3　足し算</h2>
<p>1〜9の足し算81問を、5通りの形で入力した。応答全体（前後の空白を除く）が正解の数字だけのときに正答とした。</p>
{fig("表2　入力の形ごとの正答数", ta)}
<p>学習と同じ形では、SFTの44問からGRPOの67問に増えた（誤答から正答が29問、正答から誤答が6問）。<code>=</code>を除いた形でもGRPOは67問で、この形の違いには影響されなかった。しかし、空白を入れただけの<code>2 + 9 =</code>では20問に減り、SFTの22問も下回った。文章で聞くとほぼ正解できず、<code>add 2 and 9</code>にはコードを返した。<b>GRPOで増えた正答は、数字と＋が空白なしで並ぶ形に限られていた</b>。</p>
<p>2桁と1桁の和は全問誤答だった。SFTは90問すべて、GRPOも89問で18以下の数を返しており、正解が大きくなっても、学習した答えと同程度の数しか返していない。</p>
{fig("図1　学習と同じ形の81問で、正解を出して終了する確率の分布", f1, below=True)}
<p>図1は、温度1で正解だけを出して終了する確率を問題ごとに求めたものである。平均はSFTの{st.mean(P['sft']):.2f}からGRPOの{st.mean(P['grpo']):.2f}に上がった。ただし、全体が一様に上がったのではなく、GRPOでは95%以上と5%未満に分かれた。GRPOの誤答14問では、正解の確率が最大でも{100*wrongp:.0f}%しかない。GRPOは生成した応答どうしの報酬の差で学習するため、正解がほとんど生成されない問題では差が生じにくい。<b>この14問は、同じ学習を続けても直りにくい</b>と考えられる。</p>
<h2>4　コード生成</h2>
<h3>4.1　表示の指示</h3>
<p>SFTのデータには、<code>print hello</code>に<code>print('hello')</code>と答える型の例がある。この型で指示を3段階に分け、構文が正しいかと、指示した単語をそのまま表示するコードかを別々に数えた。</p>
{fig("表3　構文の合格数と単語の一致数", tp, "温度0の件数。括弧内は温度1・5シードの平均 ± 標準偏差。事前学習モデルの単語一致は、全条件で0件だった。")}
<p>未学習の組合せには両モデルとも40件すべてで正しく答え、指示の型は学習済みの単語の間で使い回せていた。一方、SFTにない単語では、構文はほぼ合格するのに単語が一致したのはSFTで10件、GRPOで11件だった。例えばSFTは<code>display lantern</code>に<code>print('language')</code>、<code>print monkey</code>に<code>print('mouse')</code>と答えた。<b>構文の合格率だけを見ると、この誤りには気づけない</b>。</p>
<h3>4.2　コードの続き</h3>
{fig("表4　1行目から生成したコードの構文合格数", tc, "温度0の件数。括弧内は温度1・5シードの平均 ± 標準偏差。与えた1行目と生成部分をつなげて判定した。")}
<p>TinyCodesの続きは3モデルとも37件で、学習段階による差はみられなかった。自作コードの方が合格率は高いが、短い関数や単純な代入が多く、続きを書きやすかった可能性がある。2組は難しさをそろえていないため、学習外の方が得意とはいえない。</p>
<h2>5　まとめ</h2>
<ul><li>SFTは応答の形式と答えの候補を覚え、GRPOはその中で選ぶ答えを正解に寄せた。コードの構文や損失には、GRPOによる改善はみられなかった。</li>
<li>足し算81問は全問がSFTとGRPOの学習に使われている。81問の正答率は<b>学習した式をどれだけ再現できるか</b>を示すもので、足し算ができることを示すものではない。</li>
<li>81問すべてが学習済みなので、GRPOの効果が未学習の式に及ぶかはこの課題では分からない。課題2で、一部の式を除いて学習し直して調べる。</li></ul>
<h2>6　実行環境と再現方法</h2>
<p class="n">Apple M4（メモリ24GB、macOS 26.5.1）、Python 3.14.5、PyTorch 2.16.0（MPS）。公式コードは<code>c9b6e2e</code>、モデルは<code>koki0702/zero-llm-data</code>のものを用いた。評価コードはテスト7件に合格し、一括生成の結果が公式の生成関数と一致することも確認した。手順は<code>README.md</code>に記載した。</p>
<p class="n">実験コード：<code>github.com/Kobayashi817/codebot-llm-exercise</code>　AIの利用：Claude Codeを実験計画、実装、実行、集計、考察、本文の作成に用いた。</p>
""")

# ---------- 課題2 ----------
parts = {"train": ("学習用", 54), "one": ("片側除外", 9), "both": ("両側除外", 18)}
names = {"SFT": "SFT直後", "0.5": "GRPO 温度0.5", "1.0": "GRPO 温度1.0（教科書）", "1.5": "GRPO 温度1.5"}
cnt = lambda r, p: [sum(q["ok"] for q in d["runs"][r]["eval"][p]) for d in D]
pr = lambda r, p: st.mean(q["p"] for d in D for q in d["runs"][r]["eval"][p])
rate = lambda r, p: ms([100 * c / parts[p][1] for c in cnt(r, p)])


def restab(rs):
    rows = ""
    for p, (n, k) in parts.items():
        for i, r in enumerate(rs):
            rows += (f'<tr{" class=s" if not i and p != "train" else ""}><td>{f"{n}（{k}問）" if not i else ""}</td><td class="l">{names[r]}</td>'
                     + "".join(f"<td>{c}</td>" for c in cnt(r, p)) + f"<td>{rate(r, p)}</td><td>{100*pr(r, p):.2f}</td></tr>")
    return ('<table><tr><th>問題</th><th class="l">モデル</th><th>分割1</th><th>分割2</th><th>分割3</th><th>正答率（%）</th><th>正解の確率（%）</th></tr>' + rows + "</table>")


sp = D[0]["split"]; one, both = {tuple(q) for q in sp["one"]}, {tuple(q) for q in sp["both"]}
grid = '<table class="g"><tr><th>＋</th>' + "".join(f"<th>{b}</th>" for b in range(1, 10)) + "</tr>" + "".join(
    f"<tr><th>{a}</th>" + "".join(f'<td class="{"o" if (a, b) in one else "b" if (a, b) in both else "t"}">{a+b}</td>' for b in range(1, 10)) + "</tr>" for a in range(1, 10)) + "</table>"
fg, axs = plt.subplots(1, 2, figsize=(6.2, 1.85))
W = 10
for t, c in (("0.5", GY), ("1.0", BL), ("1.5", OR)):
    for ax, k in zip(axs, ("reward", "same")):
        y = [100 * st.mean(d["runs"][t]["log"][i][k] for d in D for i in range(s, s + W)) for s in range(0, 120, W)]
        ax.plot([s + W / 2 for s in range(0, 120, W)], y, color=c, lw=1.5); ax.text(117, y[-1] + {"0.5": 3, "1.0": -3, "1.5": 0}[t], f"温度{t}", color=c, va="center", fontsize=7)
for ax, t in zip(axs, ("報酬の平均（%）", "8回答の報酬が全て同じ問題の割合（%）")):
    ax.set_title(t, fontsize=8, loc="left"); ax.set_ylim(0, 103); ax.set_xlim(0, 120); ax.set_xticks(range(0, 121, 30)); ax.set_xlabel("反復")
fg.subplots_adjust(wspace=.42); f2 = svg(fg)
L = lambda t, k, a, b: 100 * st.mean(x[k] for d in D for x in d["runs"][t]["log"][a:b])
gm = {t: sum(len(x["gamed"]) for d in D for x in d["runs"][t]["log"]) for t in ("0.5", "1.0", "1.5")}
rw = {t: round(sum(x["reward"] * 216 for d in D for x in d["runs"][t]["log"])) for t in gm}
egm = {t: sum(q["reward"] and not q["ok"] for d in D for p in parts for q in d["runs"][t]["eval"][p]) for t in gm}
sec = {t: [d["runs"][t]["sec"] for d in D] for t in gm}
tg = table(["生成温度", "生成した回答", "報酬を得た回答", "うち数字だけでない回答", "学習後の評価（温度0）"],
           [[t, f"{120*216*3:,}", f"{rw[t]:,}", f"{gm[t]}（{100*gm[t]/rw[t]:.3f}%）", f"{egm[t]}問"] for t in gm])
print("task2", {(r, p): (cnt(r, p), rate(r, p), pr(r, p)) for r in names for p in parts}); print({(t, k): (L(t, k, 0, 20), L(t, k, 100, 120)) for t in gm for k in ("reward", "same")}, gm, rw, egm, sec)
page(2, "左右を入れ替えた式の学習の有無でみた<br>GRPOの汎化", f"""
<h2>1　目的と仮説</h2>
<p>課題1では、GRPO後のモデルが足し算81問のうち67問に正解した。しかし81問はすべて学習に使われており、未学習の式にも効果があるかは分からない。そこで一部の式を除いて学習し直した。未学習の式には、<code>9+2</code>を学習して<code>2+9</code>を学習していない場合と、どちらも学習していない場合がある。両者を分けなければ、足し算ができるようになったのか、左右の入れ替えに対応しただけなのかを区別できない。</p>
<p>本番の実行前に、次の仮説を<code>plan.md</code>に記録した（コミット<code>4b6e05f</code>）。</p>
<ul><li><b>仮説1</b>　学習用の正答率は上がる。片側だけ除いた式の上昇は学習用より小さく、両側を除いた式はほとんど上がらない。</li>
<li><b>仮説2</b>　生成温度が低いと、8回答の報酬が同じになって学習に使えない問題が増え、学習用の伸びが教科書の設定より小さくなる。</li>
<li><b>仮説3</b>　生成温度が高いと、報酬は得るが数字だけではない回答が増え、共通の採点では誤答が増える。</li></ul>
<h2>2　方法</h2>
<h3>2.1　問題の分割</h3>
{fig("図1　分割1での81問の分け方（行が左の数、列が右の数、マス内は和）", grid, '<span style="display:block;text-align:center"><span style="background:#dfe9ef">　</span> 学習用54問　<span style="background:#f0b98f">　</span> 片側除外9問（左右を入れ替えた式は学習用）　<span style="background:#a63d2f">　</span> 両側除外18問（9組の両方の順）</span>', below=True)}
<p>1回の分け方に結果が左右されないよう、乱数で3通りの分割を作った。どの分割でも、1〜9の全ての数字が学習用の式の左右両方に現れ、除いた式と同じ和になる別の式が学習用に残る。これにより、「見たことのない数字や答えだから解けない」という説明を除ける。</p>
<h3>2.2　学習と採点</h3>
<p>分割ごとに、事前学習モデルから27問を除いた1,065件でSFTを1回行い（500回更新、学習率3×10<sup>−4</sup>、バッチ32）、その重みからGRPOを行った。GRPOは1問につき8回答を生成し、最後の整数が正解なら報酬を1とする教科書の設定である。1バッチ27問、120反復（全問を60周）、各2回更新、学習率7×10<sup>−6</sup>、生成の上限は16トークンとした。</p>
<p>最小構成は生成温度1.0での比較である。<b>拡張として生成温度を0.5、1.0、1.5に変え</b>、それぞれ3分割で学習した（SFT 3回、GRPO 9回）。乱数シードは分割番号kに対し、分割が1000+k、SFTが2000+k、GRPOが3000+kである。採点は全条件で共通とし、温度0の応答全体が正解の数字だけなら正答とした。あわせて、正解だけを出して終了する確率（温度1）も求めた。</p>
<h2>3　最小構成：未学習の式に対する効果</h2>
{fig("表1　SFT直後とGRPO後の正答数（生成温度1.0）", restab(["SFT", "1.0"]), "正答率は3分割の平均 ± 標準偏差で、分け方、SFT、GRPOの乱数によるばらつきをまとめて含む。正解の確率は全問の平均。")}
<p>学習用の正答率は78.4%から92.6%に上がった。片側除外は27問中5問から8問に増えたが、増えたのは2つの分割だけで、問題数も少ない。両側除外は<b>3分割の計54問で、学習の前後とも正答が0問</b>だった。結果は仮説1と合うが、片側除外の上昇ははっきりした効果とまではいえない。</p>
<p>両側除外では、正解の確率も{100*pr('SFT','both'):.2f}%から{100*pr('1.0','both'):.2f}%に下がった。正答が増えないだけでなく、<b>正解からはむしろ遠ざかっている</b>。誤答は正解の近くに集まり、GRPO後の54問中50問が正解との差2以内だった。分割1の<code>7+3</code>は11、<code>4+3</code>は8である。大きな数どうしなら答えも大きいという傾向はつかんでいるが、正確な和は求められていない。</p>
<p>入れ替えにも対応できたとはいえない。左右を入れ替えた式を学習していても、GRPO後に両者の答えが一致したのは27問中11問で、SFT直後の11問から変わらなかった。一方、両方の順を学習した式では54組すべてで答えが一致した。これは入れ替えの規則を使ったというより、両方の式を別々に覚えた結果と考えるのが自然である。</p>
<h2>4　拡張：生成温度の影響</h2>
{fig("表2　生成温度ごとのGRPO後の正答数", restab(["0.5", "1.0", "1.5"]))}
{fig("図2　学習中の報酬と、報酬に差がつかなかった問題の割合（10反復ごと、3分割の平均）", f2, "報酬は各条件の生成温度で得た値なので、条件間でモデルの性能を直接比べるものではない。", below=True)}
<p><b>仮説2は支持されなかった。</b>最初の20反復で報酬に差がつかなかった問題は、温度0.5で{L('0.5','same',0,20):.0f}%、1.0で{L('1.0','same',0,20):.0f}%、1.5で{L('1.5','same',0,20):.0f}%だった。温度が低いほど学習に使えない問題が増える点は予想どおりだが、学習用の正答率は温度0.5が96.3%で最も高い。温度1.0との差は分割ごとに3問、3問、0問と小さいものの、少なくとも温度0.5が不利にはならなかった。</p>
<p>温度1.5では、報酬に差がつく問題が最も多いにもかかわらず、学習用は75.9%とSFT直後の78.4%を下回った。温度0の評価では最も確率の高い答えだけが問われる。温度0.5で生成すると、この答えと有力な別の答えとの比較に学習が集中する。温度1.5では、評価時には選ばれない確率の低い誤答との比較が増え、最上位の答えを正すことに結びつきにくかったと考えられる。ただし、これは結果をみた後の解釈であり、直接確かめてはいない。</p>
<p>両側除外はどの温度でも0問だった。生成温度は<b>学習した式をどれだけ正確に再現するか</b>には影響したが、未学習の式を解けるようにはしなかった。</p>
<h2>5　報酬と期待する応答のずれ</h2>
{fig("表3　学習中に報酬を得たが、数字だけではなかった回答（3分割の合計）", tg)}
<p>報酬は最後の整数しか見ないため、期待と異なる応答にも与えられる。実際に、温度0.5では<code>10.10</code>、温度1.0では<code>10 inverts between computation. Wh</code>、温度1.5では<code>17ter</code>のような回答が報酬を得た。温度1.5では{gm['1.5']}件と、1.0の{gm['1.0']}件より増えた。</p>
<p>しかし報酬を得た回答の0.2%に満たず、学習後の評価にはこの種の誤答が1問も現れなかった。<b>仮説3は、件数が増える点だけが当てはまり、採点への影響はなかった</b>。温度1.5の正答率が低いのは余分な文字のためではなく、数字そのものの誤りによる。SFTの時点で数字だけを答える形が定着しており、抜け道となる応答がほとんど生成されなかったためと考えられる。今回問題にならなくても報酬の抜け道は残っているので、応答全体を採点する方が安全である。</p>
<h2>6　まとめと限界</h2>
<ul><li>GRPOは学習した式の正答率を上げたが、両方の順を除いた式は1問も解けるようにならず、正解を出す確率はむしろ下がった。</li>
<li>片側除外の正答はわずかに増えたが、入れ替えの規則を獲得した証拠は得られなかった。</li>
<li>生成温度は低い方が学習用の再現に有利だったが、差は小さく、3回の実験では確定できない。</li>
<li>各条件は分割ごとに1回で、分け方と学習の乱数の影響を分けられない。対象も1桁の足し算と小さなモデルに限られる。</li></ul>
<h2>7　実行環境と再現手順</h2>
<p>Apple M4（メモリ24GB、macOS 26.5.1）、Python 3.14.5、PyTorch 2.16.0（MPS）を用いた。公式コードは<code>c9b6e2e</code>、事前学習モデルは<code>koki0702/zero-llm-data</code>のものである。3分割を同時に実行し、GRPOは1回あたり{min(map(min,sec.values())):.0f}〜{max(map(max,sec.values())):.0f}秒かかった。次の順に実行すると再現できる。評価コードはテスト7件に合格した。</p>
<p class="n"><code>bash setup.sh</code> → <code>python -m unittest test_eval</code> → <code>python train2.py 1</code>（2、3も同様） → <code>python sum2.py</code></p>
<p>公式のGRPOとの違いは、同じ長さの入力をまとめて生成する点、生成の上限を16トークンにした点、反復数とバッチの大きさである。SFTでは計算を省くため、損失に関係しない末尾の余白を除いた。</p>
<p class="n">実験コード：<code>github.com/Kobayashi817/codebot-llm-exercise</code></p>
<h2>8　担当とAIの利用記録</h2>
<p class="n">担当：<span class="todo">（各自の担当を記入）</span></p>
<p class="n">AIの利用：Claude Codeを実験計画、仮説、実装、実行、集計、考察、本文の作成に用いた。対話の記録：<span class="todo">（保存先を記入）</span></p>
""")
