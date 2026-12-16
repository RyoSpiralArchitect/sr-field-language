# 🌀 sr-field-language

**同じ内容でも、何が引用され、何が訂正され、何がいま有効かで答えは変わる。** その区別が、出典を残す場と、次の語を生成する言語モデルにどう表れるかを測る実験リポジトリ。

> 目録には「箱は赤」とある。実物の色は青だ。<br>
> 目録には「箱は青」とある。実物の色は赤だ。

文字ごとの出現回数は同じで、目録上の色は異なる。この対と、問い方だけを変えた対を比べる。表現から正解を読めるか、共有空間に差が残るか、生成器が答えを選べるかを別々に記録する。

## 選択肢の先頭の記号を指定する

C/D で答える問題で「記号を1文字だけで答えてください。」に「選択肢の先頭の」を加えた。指定外の A/B で始めた回答は57/512件から64/512件に変わり、減少は確認できなかった。C と D を先頭に置いた後の即時終了率は98.83%から97.36%に下がった。

[ここまでの観測](docs/observations.md) · [v0.1b.2 の事前計画](docs/referent.md) · [回答がどう変わったかと4条件の検算](results/2026-12-16-cues/)

## 記号を再掲しない指示

[v0.1b.1 の計画と手順](docs/symbol.md)では、末尾を「記号を1文字だけで答えてください。」に替える。本文と選択肢が同じ前回の2条件に対応付け、指定記号での開始と、その直後の終了を分けて比較する。

## 文字と位置の切り分け

[v0.1b の観測計画と再現手順](docs/position.md)では、候補の行順と回答指示に書く順を個別に反転する。新しい64問で A/B と C/D を対比し、同じ文字を置いた直後の終了率と自然回答を別々に記録する。

## 3軸への拡張

[v0.1a.1 の観測手順](docs/three-axes.md)では、先頭の A/B の選好、指定の文字で始める確率、同じ文字の直後に終わる確率を追う。前回の生成は保持し、A と B の続きは別々に測定する。

## 最初の観測

Furnace の RTX 5090 で Qwen3-1.7B と multilingual-e5-small を実行した。評価32件のうち指定どおりの正答は17件、選択誤りは1件、形式不正は14件。否定の8件はすべて文章で答え始め、8トークンで打ち切られた。誤答検出の判定は保留。

[結果と解釈](results/2026-12-15-smoke/) · [構造を交換した全32例の出力](results/2026-12-15-smoke/cases.md) · [五点プローブと残存率](results/2026-12-15-smoke/report.md)

## 実装範囲

設計 v0.1.1 に基づく **v0.1a** から **v0.1b.2** までの観測。場の基準条件 F0 は、出典付きの台帳を保持し、見えている発話の全文を役割付きで再符号化する。両モデルは凍結。比較スコアで出力を変更する経路はない。

```text
                 同じ時点までの可視イベント
                      │           │
           role-lines │           │ Qwen chat template
                      ▼           ▼
  multilingual-e5-small          Qwen3-1.7B
                e [384]           h [2048]  block 17 の最終 prompt 位置
                      │           │
              W(e−μe) ▼           │
               m [2048]           │
                   Uᵀ │           │ Uᵀ(h−μh)
                      ▼           ▼
                 z_F [64]       z_G [64]
                      └─── r = z_F − z_G
```

- **保持**　入力、訂正先、未解消の解釈、生成履歴、測定参照を分ける。回答は完了後に `model_output` として追加する。
- **可読性**　引用・否定・指示対象・訂正について、上の五点、文字頻度などの表層特徴、訓練ラベル置換の線形プローブを比較する。
- **不一致**　通常文で校正した残差のスコアと、最初のトークン分布のエントロピーによる誤答識別を比べる。内部への介入による修復や保持への効果は未測定。

[実験契約](field_language/contract.json) · [データと分割](docs/datasets.md) · [測定方法と限界](docs/protocol.md)

## Furnace から始める

実験機は SpiralReality-furnace。セットアップ済みの環境では、Mac のクリーンな Git checkout から次を実行する。

```sh
./scripts/furnace.sh smoke
```

ローカルの HEAD をアーカイブし、Furnace の新しいディレクトリで校正、観測、オフライン解析を行う。重みは固定リビジョンのキャッシュから読む。レポートは手元の `runs/<job>/run/analysis/report.md`、全配列は Furnace の `~/work/sr-field-language/jobs/<job>/run/runtime/` に残る。`pilot` は本数を増やす別の実行で、未使用の構造課題を消費する。

### 新しい Linux 環境での準備

Python 3.12 と uv を使用する。下の例は CUDA 13.2 向け。Furnace のランチャーは `~/work/sr-field-language/.venv` を使う。重みの取得はオンラインで一度だけ行う。

```sh
envdir="$HOME/work/sr-field-language/.venv"
uv venv --python 3.12 "$envdir"
uv pip install --python "$envdir/bin/python" --torch-backend cu132 -r requirements-furnace.txt
source "$envdir/bin/activate"
python scripts/cache_models.py --download
```

実験機で checkout から直接実行する場合は以下の通り。全段階で同じコードと環境を使う。

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m field_language prepare --profile smoke --out runs/first
python -m field_language observe --backend hf --device cuda --out runs/first
python -m field_language analyze --out runs/first
```

### 重みを取得せずに検査する

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m scripts.review_cues
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m field_language run --out runs/wiring
```

最後のコマンドは乱数初期化した小型 BERT と小型 Qwen3、テスト用の文字トークナイザーを使う。性能評価には使えない。すべての実行で新しい出力先を指定する。失敗記録と既存の結果は上書きしない。
