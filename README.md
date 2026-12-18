# 動画蒸留での条件付き分散と決定時刻

`CODEX_EXPERIMENT.md` 第1〜8節用の実装です。公開済みの教師 T、4 ステップ教師 T4、DMD2 学生 S、初回だけ ReSeed を加えた S+R を扱います。生成器はすべて凍結します。第9節の学習・介入は別段階です。

## 環境とテスト

このディレクトリで `./in-env` を使うと、同梱環境の `torch.sif` で `uv` を起動し、プロジェクト環境を `set_env` に固定します。Python 3.12 と PyTorch 2.11.0+cu126 はイメージから、追加パッケージは `uv.lock` から読みます。既に `set_env` がある場合は最初の行を省けます。

```bash
./in-env uv venv --system-site-packages --python /usr/bin/python3.12 set_env
./in-env uv sync --locked --extra wan
./in-env uv run --extra wan pytest -q
./in-env uv run ruff check .
./in-env uv run ruff format --check .
./in-env uv run --extra wan mypy .
```

`--system-site-packages` はイメージの PyTorch と CUDA を共有するために必要です。
`pyproject.toml` では uv が別の PyTorch をインストールするのを防いでいます。
CPU のテストでは実験用の重みを取得しません。`wan` 追加依存には Diffusers と Transformers が入っており、UniPC の履歴復元とプロンプト処理のテストにも使います。
合成テストは pytest の一時ディレクトリ内だけに動画・集計・図を作成します。

## 後日実験を始めるとき

重みの取得方法、固定 revision、ライセンス、公式動画実装との照合内容は [WAN.md](WAN.md) にあります。
`USE_GPU=1` は Singularity に `--nv` を渡します。割り当て済みの GPU だけを使用してください。
次のうち `doctor` と `plan` は推論を行いません。実験は `run` で開始します。

```bash
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp doctor
./in-env uv run -m futures_exp plan --config configs/smoke.yaml
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp run --config configs/smoke.yaml --run-dir runs/smoke-01
./in-env uv run -m futures_exp analyze --run-dir runs/smoke-01
./in-env uv run -m futures_exp plan --config configs/pilot.yaml --cost-from runs/smoke-01
```

実測時間がない場合、時間と容量の見積もりは `null` です。`--cost-from` は形状・モデル設定が一致する実測 run から、手法と処理の種類ごとに最も近い残区間を選び、生成時間を NFE に比例させます。概算には動画の計測時間と保存状態の容量を含めます。重み、モデルの初回読み込み、失敗と再試行、分析時間は別に確保します。
スモークの `blind/` で軌跡を目視確認し、費用と計測可能率を確認してから次の規模に進みます。

| 設定 | 条件 | 親 | 分岐点 | 枝 | 幅×高さ | 用途 |
|---|---:|---:|---:|---:|---|---|
| `smoke.yaml` | 2 | 2 | 2 | 2 | 256×256 | 専用の F90・R90、動作と費用の確認 |
| `small.yaml` | 4 | 5 | 4 | 3 | 256×256 | 追跡性能と時間分解能の確認 |
| `pilot.yaml` | 20 | 8 | 6 | 3 | 256×256 | 予備実験 |
| `reference.yaml` | 4 | 5 | 4 | 3 | 832×480 | 公開解像度の別集計 |

共通設定は [configs/common.yaml](configs/common.yaml)、プロンプト本文と文言対・カメラ・指定有無は [configs/prompts.yaml](configs/prompts.yaml) にあります。標準は81フレーム、16 fps。主設定の予備実験は通常640本、λ=1 の分岐2,880本で、既定ではさらに λ=0.5 の感度分析2,880本、無摂動960本、開始時引き直し320本を計画します。設定変更時は別 YAML で `extends: pilot.yaml` と `reason` を指定し、変更する項目だけを上書きできます。辞書の上書きは1階層です。

### 小バッチ・再開・再集計

```bash
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp run --config configs/small.yaml
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp run --config configs/pilot.yaml --limit-conditions 1
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp run --config configs/pilot.yaml --resume --limit-conditions 1
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp run --resume --run-dir runs/smoke-01
./in-env uv run -m futures_exp analyze --run-dir runs/smoke-01
```

- `--limit-conditions` は未完了の条件を指定数だけ選び、各条件で全群と教師の枝を処理します。モデルは同時に1群だけ読み込みます。学生のファイルが欠けても教師の出力を保存し、未完了で終了します。
- `--run-dir` の省略時は `runs/` 下に自動命名します。`--config … --resume` は自動命名した互換 run の最新を選び、該当なしなら新規作成します。手動命名した run は `--run-dir` で指定します。設定、プロンプト、時刻列、実装、依存ロック、プロトコルの変更は既存 run への混入を防ぐため検出します。
- 複数 GPU の場合は、各ワーカーで同じ `--config` と `--run-dir runs/pilot-01 --resume --shards 2` を使い、`--shard 0` と `--shard 1` を分けます。各プロセスからは割り当てられた GPU を1枚ずつ見せます。条件 ID 順の決定的な分割で同じ親の全タスクをまとめ、タスク単位のロックを使います。再開時は1枚に戻せます。
- 同条件・同じ親の初期ノイズを群間で共有し、SHA-256 を照合します。親・枝・対照用の CPU 乱数は ID から個別に導出します。教師の通常軌道で分岐直前の潜在、テキスト、時刻、UniPC の履歴を保存します。各枝はその状態を読み直し、残りだけを計算します。λ=0 の再開は最終潜在を通常生成と直接照合します。
- 動画と因子行を同じタスクとして確定します。再開時はチェックサムの一致した出力を再利用します。破損したタスクだけを `quarantine/` に移し、途中状態も失われていれば直前の有効な状態から復旧します。`analyze` は検証済みの出力を読み、CSV、集計、図、報告を再構築します。欠落や破損が残れば未完了として扱います。

## 計測と統計

運動は画面の右・下を正とし、幅・高さと秒で正規化します。OpenCV の輪郭・色・予測位置でコンパクトな物体を追跡し、物体をマスクした背景の KLT と RANSAC でカメラ移動と拡大を補正します。複数物体では最初に左にある対象を主軌跡とします。衝突は対象間の距離、床や壁との接触は停止・反転と支持面の検出で評価します。未観測、遮蔽、追跡失敗と観測できた非接触を区別します。実写風映像への適用精度は未確認です。追跡対象の取り違えや静止判定を `blind/` で点検してください。

- H2 は通常生成の条件内不偏分散から比を求め、条件ごとに等重みで平均します。計測下限は分散単位の暫定値です。位置は1画素、イベント時刻は1フレームを目安にしています。判定不能は欠測とし、分母が下限以下なら比を定義しません。
- H4 は実際の σ から生成進捗 u を決め、異なる内部ステップに分岐点を割り当てます。全枝が有効な親だけで有限枝数を補正し、全時刻で使える条件の R を平均します。最初の R < 0.5 を線形補間し、打ち切りと再交差を記録します。親に属する枝・時刻・手法をまとめて条件と親を再標本化します。既定は2,000回。教師で選んだ因子の τ と ρ の正の Spearman 相関が H4 の予測です。
- 独立確認は教師の通常軌道のクリーン推定値を 4×2×2 にプールし、条件ごとに訓練親の平均を引いた Ridge 回帰で最終因子を予測します。末尾の各4分の1の親を検証・テストに使い、条件平均に対する二乗誤差の改善率を検証側で判定します。親が5件未満の場合は省略します。
- 補助評価の RGB 縮小特徴の距離、Laplacian 分散、フレーム差は簡易指標です。DINOv2・VBench の値としては扱いません。

### run の保存物

| パス | 内容 |
|---|---|
| `protocol.md`, `manifest.json` | 測定前の採用基準、予算、実行環境、設定、コードと重みの版、時刻列、全タスク |
| `jobs.jsonl`, `STATUS.md` | 試行、失敗、隔離、完了、NFE、時間、VRAM、再開方法 |
| `tasks/`, `states/`, `blind/` | 可逆 RGB 動画、因子と追跡診断、集約特徴、途中状態、匿名の軌跡付き動画 |
| `measurements.csv` | 1動画×1因子の値、単位、判定可否・理由、親・枝・時刻、動画への参照 |
| `summary/` | 条件別統計、分散比・差・分布距離、R と τ、順位相関、95%区間、判定可能率、感度分析、費用の JSON |
| `figures/`, `REPORT.md` | PNG と PDF の代表図・全因子図、判定保留を含む日本語の要約 |

## Toy とプローブ

以下は後日の独立した評価用です。空の出力先を指定します。

```bash
./in-env uv run -m futures_exp toy --output runs/toy-01 --samples 8
USE_GPU=1 ./in-env uv run --extra wan -m futures_exp probe --config configs/pilot.yaml --output runs/probe-01
./in-env uv run -m futures_exp score-probes --output runs/probe-01
```

Toy の入力は高さごとに共通の1枚です。`inputs/` に画素ハッシュで保存し、真値 `truth.json`、追跡 `tracked.json`、誤差 `errors.json` と高さ別分布・平均落下時間二乗の傾き `summary.json` を分けます。`--scene pin` と `--right-probability` で釘の分岐、`--scene collision` で反発も扱えます。これは計測器の較正で、Toy 教師・学生の学習は含みません。

H1 は [公式の逆サンプリング実装](https://github.com/ParsaEsmati/videodiffusionphysics/blob/main/models/wan_inversion.py) を参照した Toy による部分再現です。同じ高さの左右・全時刻・派生系列を同じ分割に固定します。前向き加噪と、教師でクリーンからノイズへ進める Euler・Heun の20 / 100ステップを分け、逆向き格子を学生の学習時刻に合わせます。CFG は無効です。教師から学生に同じ入力状態を渡し、ハッシュを照合します。入力潜在、VAE の絶対時間差分、クリーン推定値、中間特徴、ラベルシャッフルを比較します。
`scores.json` は線形・小規模 MLP の転移と再学習、テスト R²、クリーン推定値への追加寄与 ΔR² を含みます。`score-probes` は保存された集約特徴から再評価します。
