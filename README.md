# Narrative-Nano — 超軽量クライアント側文芸推論モジュール

> **2026-12-01 現行ステータス**:
> - `main`（`ec515e8`, 2026-11-23 / コード本体 `752e6c9`, 2026-11-10）。`v18` リークフリーコーパス訓練モデル（INT8 ONNX 2.69 MB / 2,825,756 bytes、C++/Wasm カーネル `dist/narrative_core.wasm` 262 KB、Wasm P50 推論 1.01 ms、139 tests PASS）を提供。
> - **ONNX モデル正規配布（2026-12-01）**: `narrative_nano_v18_int8.onnx` を GitHub Releases（タグ `model-v18-int8`）にて `SHA256SUMS.txt` 付きで正規配布中。
> - **限界と位置づけ**:
>   - **Plotailor / WorldCraft 向け**: `@worldcraft/narrative-nano` としてエディタ側の高速補助推論に引き続き有効。
>   - **USIR v5 / Nishiki 向け**: 無括弧会話の単独再現率が 26.67%（4/15）にとどまるため、精密なオフライン場面注釈（`sensor.v2`）はローカル `qwen2.5:14b`＋強モデルハイブリッド（`ughirose/usir` `scripts/sensor_runner/`）へ移行済みです。
> - ドキュメント索引は [docs/INDEX.md](docs/INDEX.md)、4プロジェクト統合正本は Google Drive `05_Nishiki_錦/00_INDEX_AND_SSOT/` を参照してください。

---

## ONNX モデル配布・取得

- **GitHub Releases**: https://github.com/ughirose/narrative-nano/releases/tag/model-v18-int8
- **配布アセット**:
  - `narrative_nano_v18_int8.onnx`（2,825,756 bytes）
  - `SHA256SUMS.txt`（SHA256: `9693d396e124a01dbb9587c638799d4e3eee5f52445e09283491a823845ed045`）
- **Plotailor 側からの取得（`fetch:onnx`）**:
  - `ughirose/worldcraft` モノレポ上で `pnpm --filter @worldcraft/editor run fetch:onnx`（実体: `plotailor/scripts/fetch-onnx-model.mjs`）を実行すると、上記リリースからモデルを取得し、ファイルサイズおよび SHA256 を検証の上 `plotailor/public/models/narrative_nano_v18_int8.onnx` へ配置します。

---

## 主要スクリプト・コマンド

```bash
pnpm run typecheck
pnpm run test
```

## ライセンス

本リポジトリは [MIT License](LICENSE-MIT) または [Apache License, Version 2.0](LICENSE-APACHE)（`MIT OR Apache-2.0`）のいずれかを選択できるデュアルライセンスの下で公開されています。
