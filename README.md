# 市場コンディション（オニール／ミネルヴィニ流の自分用ダッシュボード）

毎営業日の米国市場引け後に自動で更新され、指数の分配日（DD）・フォロースルー日（FTD）と、
投資適正の色（青／黄／赤）をひとつのページで確認できる。すべて無料の枠で動く。
判定ロジックは、moomooで使っている「マーケット環境バー」の式をそのまま移植したもの。

## 仕組み

1. GitHub Actions が毎朝（日本時間 火〜土の7:30ごろ）起動する
2. `scripts/update_market.py` が S&P 500 と Nasdaq 総合の日足を取得し、判定して `site/data/market.json` を作る
3. 続けて `scripts/probe_universe.py` が「全米国株を取得できるか」のテストをして `site/data/probe.json` を作る（失敗しても無視される）
4. `site/` を GitHub Pages に公開する

## 最初の設定（1回だけ）

1. このリポジトリは **Public** にする（無料でPagesを使う条件）
2. **Settings → Pages → Build and deployment → Source** を **GitHub Actions** にする
3. **Settings → Actions → General → Workflow permissions** を **Read and write permissions** にする
4. **Actions** タブ → 左の **update-and-deploy** → **Run workflow** で初回を手動実行する
5. 緑のチェックが付いたら、Settings → Pages に表示されるURLを開く

## 日々の運用

見るだけ。ページ上部に「データ ○/○ 引け分」が出る。最終日が古いままのときは赤い警告が出るので、
**Actions** タブで失敗していないか確認する。失敗するとGitHubからメールも届く。

## 判定ルール（moomoo式）

| 項目 | 内容 |
| --- | --- |
| 分配日 | 終値が前日比 -0.2% を超えて下落し、出来高が前日より多い日。25営業日を数え、終値が+5%以上上昇した分は外す |
| 安値更新 | 直近15日の安値以下をつけた日。そこから数えた日数でFTDを判定 |
| FTD | 安値更新から4〜12営業日目に、前日比+1.25%以上で、出来高が前日より多い日。直近60日高値から5%以上下げた局面に限る |
| FTD有効 | FTDから20営業日以内。終値がFTD当日の15日安値を割らず、FTD後の分配日が4本未満の間だけ |
| 赤 | FTD有効でなく、終値が200日線の下、または（50日線の下かつ分配日4本以上） |
| 青 | FTD有効、または（終値が21EMA・50日線の上で、分配日3本以下で、赤でない） |
| 黄 | 上記以外 |

しきい値（-0.2%、+5%、3本、4本、15日、+1.25%、4日、12日、5%）は `config.json` で変更できる。
式の中に直接書かれている数字（25・20・60・21・50・200）は `scripts/rules.py` の中にある。
ストール日は、この式に含まれないため数えていない。

## よくあること

- **Actionsが失敗する**：株価の取得元（Yahoo Finance、非公式）が一時的に止まることがある。時間をおいて Run workflow をやり直す。続くときはエラーの文面をそのままClaudeに貼る
- **60日間まったく触らないと自動実行が止まる**：Actionsタブに再開ボタンが出るので押す
- **ルールを変えたい**：`config.json` のしきい値を編集してコミットする（ページ下部の「判定ルール」にも反映される）
- **ページに「データの形式が古い」と出る**：Actionsタブで Run workflow を実行して、データを作り直す

## テスト

`python -m unittest discover tests`（Actionsでも毎回実行される）。
`tests/test_rules.py` は、moomoo式を一行ずつ書き写した別実装と本番のロジックを、乱数データで突き合わせている。

## 公開リポジトリなので

ページもデータも誰でも見られる。保有銘柄・売買記録・資産額は **絶対にこのリポジトリへ入れない**。

## ファイル構成

| パス | 役割 |
| --- | --- |
| `config.json` | 対象指数としきい値 |
| `scripts/rules.py` | DD／FTD／色の判定ロジック（moomoo式の移植） |
| `scripts/update_market.py` | データ取得と `market.json` の生成 |
| `scripts/probe_universe.py` | 全米国株を取得できるかの診断（`probe.json` を作る） |
| `tests/` | 判定ロジックのテスト |
| `site/index.html` | 表示ページ |
| `.github/workflows/update.yml` | 自動実行の設定 |
