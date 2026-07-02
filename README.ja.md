# bayesian-psychometrics

English version: [README.md](./README.md)

PyMC によるベイズ心理測定。古典的なテストデータへの項目反応理論（Rasch・2PL・段階反応モデル）と、「Likert 尺度を平均すると結論の符号が逆転しうる」ことを示す順序回帰のノートブック集。

![LSAT 5項目の項目特性曲線（Rasch と 2PL の比較）](assets/icc_grid.png)

テスト・アンケートデータの分析には 2 つの習慣が根強い。項目得点を合計して総点にすること、そして Likert 回答をカテゴリ間が等間隔であるかのように平均することだ。このリポジトリでは、その裏に隠れた仮定を明示するモデルを実装する。IRT 側では受検者の能力と項目の難易度・識別力を同時推定し、識別性の制約（θ を N(0,1) に固定、LogNormal 事前分布による識別力の正値制約、順序モデルの両端閾値固定）を数式と実装の両方で示す。順序回帰側では Liddell & Kruschke (2018) の「t 検定が群差の符号を誤りうる」結果を合成データで再現し、同じ比較が実データでどう振る舞うかを確認する。すべての事後分布は R-hat・ESS・divergence の診断を通過してから解釈する。

## ノートブック一覧

| # | ノートブック | 内容 |
|---|---|---|
| 01 | [LSAT に Rasch モデル](notebooks/01_rasch_lsat.ipynb) | Bock & Lieberman (1970) の頻度表から再構成した 1,000 人 × 5 項目に 1PL を適用。位置・尺度の不定性の説明と、能力推定値が素点合計の単調関数であることの確認 |
| 02 | [2PL と適合度](notebooks/02_2pl_and_model_fit.ipynb) | 識別力を追加し、符号と難易度の大小関係を `ltm` の公表値と突合。事後予測チェックのうえ LOO で比較すると差（3.3）が標準誤差（4.4）より小さく、単純な 1PL を選ぶ判断になる |
| 03 | [段階反応モデル](notebooks/03_grm_bigfive.ipynb) | IPIP Big-Five の外向性 10 項目（5 件法・1,000 人）に GRM を適用。周辺信頼性は 0.91 だが \|θ\| = 2 を超えると事後不確実性が約 5 割増しになり、能力推定値は単純合計と相関 0.99 |
| 04 | [Likert を平均する危険](notebooks/04_dont_average_likert.ipynb) | 潜在平均が低い群のほうが観測平均は高くなる合成データを構成。Welch の t 検定は誤った符号を報告し（t = 3.8, p = 0.0001）、順序プロビットは正しい符号を回復する（P = 0.98） |
| 05 | [実データで順序回帰](notebooks/05_ordinal_regression_real_data.ipynb) | 実際の調査項目 2 つ（英語母語 / 非母語の比較）で t 検定と順序プロビットを並走。今回は両者の方向が一致し、その「一致」をそのまま報告することの意味を論じる |

## セットアップ

Python 3.11。

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
jupyter lab
```

ノートブック 01・02・04 はダウンロード不要（再構成した LSAT サンプルはコミット済み、04 は自前でデータを生成する）。03・05 は IPIP データが無ければ自分でダウンロードスクリプトを呼び、それも失敗した場合は合成データである旨を明示したフォールバックで動く。

`.env` は任意。`DATA_DIR` の既定値は `./data`（`.env.example` を参照）。

テスト:

```
pytest            # 高速な単体テスト
pytest -m numeric # 真値回復・符号逆転の数値検証（MCMC を実行）
```

## データとライセンス

| データセット | 取得元 | ライセンス | このリポジトリへのコミット |
|---|---|---|---|
| LSAT（5 項目・1,000 人） | Bock & Lieberman (1970), Psychometrika 35(2) の反応パターン頻度表から再構成 | 論文に公表された研究データ（下記注記） | `data/sample/lsat.csv` |
| IPIP Big-Five（BIG5） | Open-Source Psychometrics Project, openpsychometrics.org/_rawdata/ | 明示的なライセンス文なし（下記注記） | なし。ダウンロードスクリプト経由のみ |
| Likert 逆転データ | `psychmet.data.simulate_likert_reversal` | MIT（実行時に生成） | 生成コードのみ |

注記:

- LSAT: 同じデータは GPL ライセンスの R パッケージ `ltm` に同梱されているが、GPL パッケージからの抽出を避け、原論文に印刷された頻度表から反応行列を展開した。出典はファイル先頭コメントと本 README に明記する。データへの権利は主張しない。公表済み頻度表の著作物性が薄いという整理は編集上の判断であり、法的助言ではない。`ltm` はノートブック 02 で突合する参照推定値の出所としてのみ引用する。
- IPIP Big-Five: データページには「回答者は研究利用に同意した」「匿名データ」との記載があるが、明示的なライセンス文はない（第三者ミラーに付いている DbCL 表記はアップローダーが付与したもの）。このため生データはコミットせず、`scripts/download_data.py` による取得に限定する。

## 扱う範囲と限界

- 単一次元・単一集団の IRT に限る。多次元 IRT・DIF（特異項目機能）・3PL（当て推量）・等化・適応型テストは扱わない。
- Big-Five のサンプルはオンラインテストの自己選択回答者であり、性格や集団差についての実質的な主張はしない。ノートブックの目的は手法の比較である。
- 順序回帰は 2 群比較（群別分散つき）まで。共変量つき回帰や階層化は扱わない。

## 参考文献

- Bock, R. D. & Lieberman, M. (1970). Fitting a response model for n dichotomously scored items. Psychometrika, 35(2), 179-197.
- Liddell, T. M. & Kruschke, J. K. (2018). Analyzing ordinal data with metric models: What could possibly go wrong? Journal of Experimental Social Psychology, 79, 328-348.
- Rizopoulos, D. (2006). ltm: An R package for latent variable modeling and item response theory analyses. Journal of Statistical Software, 17(5).
- Open-Source Psychometrics Project, openpsychometrics.org.

## ライセンス

コードは MIT。データの条件は上記のとおり。
