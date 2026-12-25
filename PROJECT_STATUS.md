# プロジェクトの状況

仕様書 `00_README.md`〜`04_task_plan_and_review.md` に対する現状。数値の根拠は `validation_report.md`、
仕様との差の一覧は `GAP_ANALYSIS.md` にある。

## 完成の定義（`00` §5）

| # | 項目 | 判定 | 現状 |
|---|---|---|---|
| 1 | CLASS と全 ℓ で5%、ℓ≤1000 で3%以内 | 達成 | TT の最大差 0.70%、中央値 0.33% |
| 2 | ℓ₁=220±5、ピーク比が検証表の範囲 | 達成 | ℓ₁=220、ℓ₂/ℓ₁=2.43、H₂/H₁=0.464 |
| 3 | 本文 190–215 ページ、図 約60点が `make figures` で再生成 | 一部 | 図は63点。本文は134ページ（「200ページは必須でない」との指示による） |
| 4 | NB0–NB8 が nbconvert で完走 | 達成 | 9冊とも全セル実行済み。CI でも毎回実行 |
| 5 | `04` §5 の最終チェックリスト | 一部 | `validation_report.md` §6。残りはスライドとの並置比較と、第三者による検算 |

## 成果物

- **`cmbcore/`** 背景、再結合（Saha→Peebles、再電離）、摂動（強結合、温度・偏光・質量のあるニュートリノの階層）、
  スペクトル（TT/EE/TE、項別の分解）、解析式。
- **`textbook/`** 全14章、付録A〜H、序文、記法表、文献、索引。演習は各章4問、略解は付録G。導出契約33件の対応表は付録H。
- **`notebooks/`** ソースは `notebooks/src/NB*.py`。`.ipynb` は生成物なので直接編集しない。
- **`scripts/`**

| スクリプト | 役割 |
|---|---|
| `make_spectra.py` | cmbcore と CLASS のスペクトルを計算し `notebooks/data/*_cache/*.csv` に保存 |
| `make_values.py` / `make_values_tex.py` | 本文の数値 → `figures/values.json` → `textbook/values.tex`。`--check` は保存値との照合 |
| `make_figures.py` | ノートブックのソースと模式図を実行し、全図と `figures/manifest.yaml` を作る |
| `make_notebooks.py` | ソースから `.ipynb` を作る |
| `make_notation.py` | `notation.yaml` → 記法表。本文で使われているか、定義の式があるかを照合 |
| `audit_textbook.py` | 導出契約、相互参照、図、手書きの数値、演習と解答、囲みを検査 |

- **CI** テストと数値の照合 / ノートブック9冊の実行 / 図・監査・PDF 組版。PDF は CI の成果物 `textbook` から取得できる。

## 使い方

```bash
pip install -e ".[dev]"
make all        # テスト、数値、図、ノートブック、監査（数分）
make book       # textbook/main.pdf（lualatex と luatexja が必要）
make spectra FORCE=--force   # cmbcore の数値計算を変えたときだけ。CLASS の再計算には classy が必要
```

## 残っている作業

1. **添付スライドとの並置比較**（`04` §3-4）。再現図8点はあるが、スライドのファイルがリポジトリにないので並べられない。
2. **第三者による検算**（`04` §5-A）。計量・Einstein 方程式・強結合などは `tests/test_derivations.py` で記号計算と照合したが、
   人または別の担当者による通読はまだである。
3. **Winther のコードとの比較**（`00` §4）。CLASS との比較で代えており、行っていない。
4. 省いた物理: レンズ効果、ヘリウム、テンソル摂動。大きさは CLASS で示した（本文 14.5 節）。
