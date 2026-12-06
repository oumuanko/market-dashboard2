# 市場コンディション（オニール／ミネルヴィニ流の自分用ダッシュボード）

毎営業日の米国市場引け後に自動で更新され、指数の分配日（DD）・ストール・フォロースルー日（FTD）と、
投資適正の色（青／黄／赤）をひとつのページで確認できる。すべて無料の枠で動く。

## 仕組み

1. GitHub Actions が毎朝（日本時間 火〜土の7:30ごろ）起動する
2. `scripts/update_market.py` が S&P 500 と Nasdaq 総合の日足を取得し、判定して `site/data/market.json` を作る
3. `site/` を GitHub Pages に公開する

## 最初の設定（1回だけ）

1. このリポジトリは **Public** にする（無料でPagesを使う条件）
2. **Settings → Pages → Build and deployment → Source** を **GitHub Actions** にする
3. **Settings → Actions → General → Workflow permissions** を **Read and write permissions** にする
4. **Actions** タブ → 左の **update-and-deploy** → **Run workflow** で初回を手動実行する
5. 緑のチェックが付いたら、Settings → Pages に表示されるURLを開く

## 日々の運用

見るだけ。ページ上部に「データ ○/○ 引け分」が出る。最終日が古いままのときは赤い警告が出るので、
**Actions** タブで失敗していないか確認する。失敗するとGitHubからメールも届く。

## よくあること

- **Actionsが失敗する**：株価の取得元（Yahoo Finance、非公式）が一時的に止まることがある。時間をおいて Run workflow をやり直す。続くときはエラーの文面をそのままClaudeに貼る
- **60日間まったく触らないと自動実行が止まる**：Actionsタブに再開ボタンが出るので押す
- **ルールを変えたい**：`config.json` のしきい値を編集してコミットする（ページ下部の「判定ルール」にも反映される）

## 公開リポジトリなので

ページもデータも誰でも見られる。保有銘柄・売買記録・資産額は **絶対にこのリポジトリへ入れない**。

## ファイル構成

| パス | 役割 |
| --- | --- |
| `config.json` | 対象指数としきい値 |
| `scripts/rules.py` | DD／ストール／FTD／色の判定ロジック |
| `scripts/update_market.py` | データ取得と `market.json` の生成 |
| `tests/` | 判定ロジックのテスト（Actionsで毎回実行される） |
| `site/index.html` | 表示ページ |
| `.github/workflows/update.yml` | 自動実行の設定 |
