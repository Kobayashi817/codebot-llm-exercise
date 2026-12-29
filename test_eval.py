"""評価コードのテスト。python -m unittest test_eval"""
import sys, unittest
import torch
from common import *
from codebot.utils import generate
from train2 import split


class T(unittest.TestCase):
    def test_exact(self):
        self.assertTrue(exact(11, " 11\n")); self.assertFalse(exact(11, "1 | 11"))
        self.assertFalse(exact(11, "111")); self.assertFalse(exact(11, ""))

    def test_last_int(self):
        self.assertEqual(last_int("1 | 11"), 11); self.assertIsNone(last_int("abc"))

    def test_syntax(self):
        self.assertTrue(syntax_ok("x = 1")); self.assertFalse(syntax_ok("# x")); self.assertFalse(syntax_ok("print('a"))
        self.assertFalse(syntax_ok(""))

    def test_printed(self):
        self.assertEqual(printed_text("print('hi')"), "hi"); self.assertIsNone(printed_text("print(hi)"))
        self.assertIsNone(printed_text("x=1\nprint('hi')"))

    def test_split(self):
        for k in (1, 2, 3):
            s = split(1000 + k); tr, one, both = map(set, (s["train"], s["one"], s["both"]))
            self.assertEqual((len(tr), len(one), len(both)), (54, 9, 18)); self.assertEqual(len(tr | one | both), 81)
            self.assertTrue(all((b, a) in tr for a, b in one)); self.assertTrue(all((b, a) in both for a, b in both))
            self.assertEqual(s, split(1000 + k))

    def test_generation_matches_official(self):
        tok = load_tokenizer(); m = load_model(OFFICIAL / "codebot" / "model_grpo.pt")
        ps = [chat(q) for q in ("2+9=", "7+7=", "print hello", "create variable x", "15+3=")]
        for p, (t, _) in zip(ps, generate_text(m, tok, ps, 32, 0)):
            self.assertEqual(p + t, generate(m, tok, p, 32, 0))

    def test_prob_matches_sampling(self):
        tok = load_tokenizer(); m = load_model(OFFICIAL / "codebot" / "model_sft.pt"); torch.manual_seed(0)
        g = generate_text(m, tok, [chat("2+9=")] * 2000, 16, 1.0)
        f = sum(t == "11" and e for t, e in g) / 2000
        self.assertAlmostEqual(f, answer_prob(m, tok, chat("2+9="), "11"), delta=0.04)


if __name__ == "__main__":
    unittest.main()
