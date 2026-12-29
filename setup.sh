#!/bin/bash
# 公式コード・配布モデル・ライブラリを用意する
set -e
cd "$(dirname "$0")"
mkdir -p external
[ -d external/official ] || git clone https://github.com/oreilly-japan/deep-learning-from-scratch-6 external/official
git -C external/official checkout -q c9b6e2ed531b08dd9f451a091a34e9645148e2e2
for m in pretrain sft grpo; do
  f=external/official/codebot/model_$m.pt
  [ -f "$f" ] || curl -fL -o "$f" "https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/model_$m.pt"
done
shasum -a 256 -c models.sha256
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "source .venv/bin/activate を実行してから README.md の手順へ"
