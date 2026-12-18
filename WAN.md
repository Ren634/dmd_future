# Wan 2.1 の準備と推論規約

単体テストは公開重みを使いません。次の取得手順は後日の実機実行用です。
推論時はローカルファイルだけを読みます。既に同一 revision のキャッシュがあれば
`configs/common.yaml` の `models.teacher`、`models.student`、`models.adapter`、
`models.negative_prompt` に対応するパスを指定できます。
Singularity から見えるパスを使ってください。

## 依存関係とファイルの取得

`torch.sif` 内の PyTorch と `set_env` を使います。先に README の環境構築を済ませ、
GPU 利用時は `USE_GPU=1` を付けます。重みの合計は約 32 GB で、
学生の読み込み中はワーカーごとに展開用の一時領域も必要です。
必要に応じて `TMPDIR` を十分な空き容量のある場所に設定します。

```bash
./in-env uv sync --frozen --extra wan
mkdir -p weights
./in-env uv run --extra wan hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --revision 0fad780a534b6463e45facd96134c9f345acfa5b \
  --include 'text_encoder/*' 'tokenizer/*' 'transformer/*' 'vae/*' 'scheduler/*' \
  --local-dir weights/Wan2.1-T2V-1.3B-Diffusers
curl -fsSL https://raw.githubusercontent.com/csy2077/data-forcing-distillation/de6416cac1e06562d29aaf96a13bb0ab99099cdf/scripts/inference/prompts/negative_prompt.txt \
  -o weights/negative_prompt.txt
./in-env uv run --extra wan hf download csusupergear/wan_t2v_checkpoints_release \
  dmd2_t2v_vipe/0001000.net_model.zip dmd2_t2v_vipe/0001000.pth \
  --revision f76f075036542e9e56cdd7c9622c3360aa0f4fcd --local-dir weights
./in-env uv run --extra wan hf download Wenwu2000/ReSeed \
  adapters/wan21/seed_42/checkpoint-300/manifest.json \
  adapters/wan21/seed_42/checkpoint-300/residual_biases.pt \
  --revision d4de1ecb2197837f7e09421f460b9bbec2f370e4 --local-dir weights
```

- [教師の配布元](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)
  の表記は Apache-2.0 です。全群で UMT5、tokenizer、VAE、チャネル別平均・標準偏差を共有します。
- [学生の配布元](https://huggingface.co/csusupergear/wan_t2v_checkpoints_release/tree/f76f075036542e9e56cdd7c9622c3360aa0f4fcd/dmd2_t2v_vipe)
  のモデルカードでライセンスを確認できていません。利用・再配布の条件は配布元も確認してください。
  `models.student` には拡張子を除いたプレフィックスを指定し、両ファイルを配布名のまま保存します。
  読み込み時に ZIP から一時ディレクトリへ展開し、PyTorch Distributed Checkpoint の
  `transformer.*` 全キーと形状を照合します。別系列の `ours_wan_t2v_vipe` は対象外です。
- [ReSeed の配布元](https://huggingface.co/Wenwu2000/ReSeed/tree/d4de1ecb2197837f7e09421f460b9bbec2f370e4/adapters/wan21/seed_42/checkpoint-300)
  は上流モデルのライセンスを適用しています。動画用 manifest と残差のキー、形状、時刻、
  学習 seed 42、更新 300、学生の更新 1000 を確認します。
- 読み込み前に公開ファイルの SHA-256 を照合し、版、ハッシュ、形状、キー照合結果を記録します。
  不一致時には対象群の読み込みを中止します。学生や補正の代わりに別の重みを使う処理はありません。

## 参照実装との対応

[DFD の設定](https://github.com/csy2077/data-forcing-distillation/blob/de6416cac1e06562d29aaf96a13bb0ab99099cdf/fastgen/configs/experiments/WanT2V/config_dmd2.py)、
[教師のサンプラー](https://github.com/csy2077/data-forcing-distillation/blob/de6416cac1e06562d29aaf96a13bb0ab99099cdf/fastgen/networks/Wan/network.py)、
[学生の ODE](https://github.com/csy2077/data-forcing-distillation/blob/de6416cac1e06562d29aaf96a13bb0ab99099cdf/fastgen/methods/model.py)、
[動画用 ReSeed](https://github.com/TWWinde/ReSeed/tree/eed9a03bd85a0af8a7dc36e8da5b48d2a31f58ca/video) を参照しています。
上記の専用 checkout で `git apply --check` により動画用パッチが適用可能なことを確認しました。
[generate_multiseed.py](https://github.com/TWWinde/ReSeed/blob/eed9a03bd85a0af8a7dc36e8da5b48d2a31f58ca/video/evaluation/generate_multiseed.py)
の引数は `--models teacher,dmd2,dmd2_reseed --seeds 0,1,2,3` のようなカンマ区切りです。
このドライバーで補正を有効にするには `DFD_RESEED_ADAPTER` にチェックポイントのディレクトリを指定します。

本プロジェクトでは途中状態を分岐できるよう、Diffusers 0.35.1 上で推論ループを実装しています。
公開の形状は幅 832、高さ 480、81 フレーム、16 fps です。軽量設定では空間解像度を変更します。
時間長は 4n+1、幅と高さは 16 の倍数で、潜在の形状は (16, n+1, 高さ/8, 幅/8) です。

| 群 | ネットワーク | 更新と時間格子 | CFG | 既定の通常生成 NFE |
| --- | --- | --- | --- | --- |
| T | 教師 | UniPC 50 ステップ、flow shift 5 | 5 | 100 |
| T4 | 教師 | 学生と同じ 4 区間の Euler | 5 | 8 |
| S | DMD2 | 4 区間の Euler | 無効 | 4 |
| S+R | 同一の DMD2 | 初回だけ全 30 ブロックの出力に学習済みバイアスを加算 | 無効 | 4 |

- S の σ 境界は `[0.999, 0.937, 0.833, 0.624, 0]` で、追加の shift はありません。
  T の実数 σ と整数の入力時刻は別々に保存し、実際の UniPC の列と計画値を照合します。
  開始ノイズには FastGen と同じく最初のモデル時刻を 1000 で割った値を乗じます。
  T の既定値ではこれが 0.999、最初の σ は約 0.9998 です。
- 予測値は v = ε − x₀。UniPC の履歴、補正用の直前サンプル、次数、step index を枝ごとに保持します。
  学生の Euler 更新は FastGen の x₀ 予測から同じ ε を復元して次の σ で合成する式と代数的に等価です。
- 推論用 transformer とテキストエンコーダーは BF16 を基準に、潜在の演算と VAE は FP32 を使います。
  Diffusers が指定する一部の層は FP32 です。プローブの符号化は VAE 事後分布の最頻値を使います。
  特徴は指定ステップ・指定層の条件付き出力のみをトークン平均します。
- 公式ドライバーは異なるプロンプト間でも同じ乱数テンソルを再利用します。
  ここでは条件間で初期ノイズを独立にし、同条件・親の群間で一致させます。
  参照コードとの差には数値精度、実行経路、T4 の追加も含まれます。
  実重みの読み込み、公開実装との数値一致、GPU 上の再開一致と効果量の確認は後日の実機試験で行います。
