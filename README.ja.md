<div align="center">

# train4all

[English](README.md) | 日本語

[![CI](https://github.com/tomoking2004/train4all/actions/workflows/ci.yml/badge.svg)](https://github.com/tomoking2004/train4all/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Version](https://img.shields.io/badge/version-0.12.0-informational)

**三つのメソッドを実装すれば，学習ループが丸ごと手に入る．**

<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="assets/dashboard-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/dashboard-light.png">
  <img alt="train4all のライブ学習ダッシュボード" src="assets/dashboard-dark.png" width="100%">
</picture>

</div>

---

train4all は，PyTorch の最小限の学習フレームワークです．`BaseTrainer` を継承して `setup()`・`compute_loss()`・`compute_metrics()` を実装すれば，チェックポイント，早期終了，メトリクス，ログ，ライブ Web ダッシュボードはフレームワークが自動で受け持ちます．

**主な特長**

- **ボイラープレートなし** — サブクラス一つとメソッド三つで完成する学習ループ
- **組み立てられるエポック** — `train()` に渡した [`Phase`](docs/trainer.md#phases) の並びそのものがエポック．訓練データの一部で計算の重いメトリクスを N エポックごとに測るフェーズを足せば，曲線・ダッシュボード・早期終了までそのまま追従
- **混合精度** — CUDA では既定で bf16 の AMP を自動で有効にし，VRAM を節約してステップを高速化．古い GPU 向けの `"fp16"` への切り替えと，`amp=False` による無効化にも対応．シードを固定しない実行では，TF32 と cuDNN オートチューナーも自動で有効化（`tf32`）
- **小さな GPU でのスケール** — 勾配累積（`accumulation_steps`）による，メモリを増やさない大きな実効バッチの再現．モデルごとの `torch.compile`（`compile=True`）によるグラフ単位の高速化
- **自動チェックポイント** — 毎エポックの `latest.pth` と，監視するメトリクスが改善するたびの `best.pth`．加えて，N エポックごとの定期保存と，モデルやサブクラスなしで任意のファイルを読める `Checkpoint` リーダー
- **早期終了** — 任意の `monitor` メトリクス（`min`／`max` モード）に対する patience 方式．最良のチェックポイントの追跡も自動
- **ライブ Web ダッシュボード** — 外部ライブラリに依存しない，自己完結のページ．表示は，実行全体とエポック内のフェーズごとの進み具合，残り時間，現在の計測値，ステップごとの損失の推移，全メトリクスのチャートと表．ライト／ダークの両テーマにも対応
- **柔軟なメトリクス** — エポック単位とステップ単位の記録，JSON への書き出し，matplotlib による曲線の描画
- **スナップショット同期** — 任意のパスへの `run_dir` の複製．クラウドに同期されるストレージを指せば，長い実行の途中でも出力を保全
- **ライフサイクルフック** — ループを書き換えずに，どの段階にも処理を差し込める 14 個のフック
- **ステップキャッシュ** — 追加のフォワードパスなしでの，`compute_loss` と `compute_metrics` の間のテンソルの共有

---

## インストール

```bash
pip install git+https://github.com/tomoking2004/train4all.git
```

```python
import train4all

train4all.__version__    # the installed version
```

最初のコマンドは `main` の最新を入れます．どのバージョンにもタグが付き，何をなぜ変えたかを記した[リリースノート](https://github.com/tomoking2004/train4all/releases)があります．特定のバージョンに固定するには，URL の末尾にタグを付けます．

```bash
pip install git+https://github.com/tomoking2004/train4all.git@v0.12.0
```

---

## クイックスタート

この例は MNIST で学習するので，`torchvision` も必要です（`pip install torchvision`）．train4all 自体は `torchvision` を一切 import しないため，依存もしません．

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from train4all import BaseTrainer, Phase

BATCH_SIZE = 256


class MyTrainer(BaseTrainer):
    def setup(self):
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256,  64), nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

        self.set_models({"encoder": self.encoder, "head": self.head})
        self.set_optimizer(torch.optim.Adam)

    def compute_loss(self, batch):
        x, y = batch
        logits = self.head(self.encoder(x))
        self.set_cache("logits", logits.detach())
        return F.cross_entropy(logits, y)

    def compute_metrics(self, batch):
        _, y = batch
        preds = self.get_cache("logits").argmax(dim=1)
        return {"accuracy": (preds == y).float().mean().item()}


def make_loader(dataset, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def mnist(train: bool):
    return datasets.MNIST("data", train=train, download=True, transform=transforms.ToTensor())


train_set, val_set = random_split(
    mnist(train=True), [55_000, 5_000], generator=torch.Generator().manual_seed(0)
)

trainer = MyTrainer(
    num_epochs=5, batch_size=BATCH_SIZE, learning_rate=1e-3, seed=0,
    run_dir="run", use_dashboard=True,
)
trainer.train(
    Phase("train", make_loader(train_set, shuffle=True), training=True),
    Phase("val", make_loader(val_set)),
)
trainer.test(make_loader(mnist(train=False)), use_best=True)
```

実行すると[ライブダッシュボード](docs/dashboard.md)が開き，コンソールには整ったログが流れます．再現のためのバナー（環境，確定した設定，モデル，最適化，状態）とエポックの構成のあとは，毎エポック，フェーズ別のメトリクス表と自動のチェックポイント保存が続きます．次の画像は，この実行の出力そのものです．

<div align="center">
  <img alt="train4all のコンソール出力 — 再現のためのバナーと最初のエポック" src="assets/logs.png" width="62%">
</div>

---

## ドキュメント

以下の各ガイドは英語です．

| ガイド | 内容 |
| :-- | :-- |
| [The Trainer](docs/trainer.md) | 実装するメソッド，フェーズ，`train()` と `test()`，セットアップの補助，モデルの管理，ライフサイクルフック，ステップキャッシュ，独自のループ，リセット，状態の確認，スナップショット，GPU の補助 |
| [Configuration](docs/configuration.md) | コンストラクタの全引数とクラス定数．設定の保存と，そこからのトレーナーの再構築 |
| [Checkpointing](docs/checkpointing.md) | 保存，読み込み，独自の状態の保持，モデルもサブクラスも使わないチェックポイントの読み取り |
| [Metrics](docs/metrics.md) | エポック単位とステップ単位の記録，重み付き平均，書き出し，実行のメトリクスの読み戻し |
| [Live Dashboard](docs/dashboard.md) | ページが示すもの，`DashboardConfig` の全設定，独自のループからページを動かす方法 |
| [Notifications](docs/notifications.md) | `notify` に渡す関数，通知の中身，メール・スマートフォン・チャットへ送る例 |
| [Utilities](docs/utilities.md) | `train4all.utils` の補助の関数と型 |

---

## コントリビュート

開発環境の用意，検査の実行，画像の再生成については，[CONTRIBUTING.md](CONTRIBUTING.md)（英語）を見てください．

---

## ライセンス

[MIT](LICENSE) © 2026 tomoking2004
