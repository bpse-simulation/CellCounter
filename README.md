# CellCounter 2

Cellpose で顕微鏡画像の細胞をセグメンテーションし、フォルダ単位で **カウント・境界細胞除去・細胞ごとの計測・輪郭オーバーレイ・CSV 出力** を行うツールです。
GUI（PySide6）とコマンドライン（CLI）の両方から同じ解析エンジンを使えます。

## v1（C# / WPF 版）から変わったこと

v1 は C# の GUI から **画像 1 枚ごとに Python を起動し、毎回 Cellpose モデルを読み込み直して** いました。Cellpose‑SAM のモデルは大きいので、解析時間の多くがこの読み込みに費やされていました。そもそも解析本体（Cellpose / PyTorch / NumPy）は Python で動いているため、v2 では **すべてを Python に統一** しました。

| | v1 (C# + Python) | v2 (Python) |
|---|---|---|
| モデル読み込み | 画像ごと | **バッチ開始時に 1 回だけ** |
| 日本語（全角）パス | 不可 | **対応** |
| 構成 | C# ↔ JSON ↔ Python、Python 自動検出、タイムアウト | Python パッケージ 1 つ |
| 結果の確認 | ファイルを開いて確認 | **GUI 内で結果一覧とオーバーレイをプレビュー** |
| 計測 | 細胞数のみ | 細胞数＋**細胞ごとの面積・重心・平均輝度** |
| 推論パラメータ | モデルのみ | 直径・flow / cellprob しきい値・最小サイズ |
| 途中停止 | 即停止（結果 CSV は最後にまとめて保存） | 「停止」で現在の画像の後に止める、「強制停止」で即停止。どちらでも **処理済みの結果は CSV に残る** |
| 再現性 | settings.json（設定のみ） | settings.json に設定＋Cellpose/PyTorch のバージョン＋実行デバイス＋結果概要。**読み込んで同じ条件で再実行可能** |
| バッチ自動化 | 不可 | `cellcounter run` で CLI から実行可能 |

以下の不具合も修正しています。

- RGBA 画像で R チャンネルを捨てて A を使っていた
- オーバーレイが最大値で正規化されていたため、明るい画素が 1 つあるだけで全体が暗くなっていた（パーセンタイルで正規化するように変更）
- 輪郭抽出を細胞ごとに全画素ループしていて遅かった（ベクトル化）
- `seg.npy` の保存先ファイル名が壊れる可能性があった
- 入力フォルダと出力フォルダが同じとき、再実行するとオーバーレイ画像まで解析対象になっていた
- 警告が stderr に出ただけでエラー扱いになっていた

---

## セットアップ

1. CellCounter のフォルダ（Releases の zip を展開したもの）にある **`setup.bat` をダブルクリック** します。
2. 終わったら **`CellCounter.bat` をダブルクリック** すると GUI が起動します。

`setup.bat` は次のように動きます。**すでに使える環境がある PC では、何も入れず、何も変えません。**

- CellCounter.bat と同じ順（下記）に Python を探し、**Cellpose と PySide6 が揃っていれば**「すでに使える環境があります」と表示して終わります（GPU の種類は問いません）。
- Cellpose はあるが PySide6 がない環境を見つけたときは、新しく作らずに「この環境に PySide6 だけを追加しますか？」と聞きます（PyTorch・Cellpose には触りません）。
- どれもなければ、内容を表示して確認してから、**CellCounter フォルダの中に `.venv` を作り**、必要なものを入れます。NVIDIA の GPU があれば CUDA 版の PyTorch を入れます。ダウンロードは数百 MB〜3 GB、数分〜数十分かかります。ほかの Python や conda の環境には何も入れません。
- 新しく作るには Python 3.10〜3.13 が必要です。ない場合は、確認してから [uv](https://docs.astral.sh/uv/) で Python 3.12 を用意します（uv がなければ `%USERPROFILE%\.local\bin` に入れます。PATH やほかの Python は変えません）。uv を使うのはここだけで、Cellpose などは pip で入れます。uv を使わない場合や、ネットワークの制限で失敗した場合は、[python.org](https://www.python.org/downloads/windows/) から Python 3.12 を入れてください（「py launcher」も入れる）。

| コマンド（コマンドプロンプトで実行） | 内容 |
|---|---|
| `setup.bat check` | CellCounter.bat が使う Python と GPU を表示するだけ |
| `setup.bat use <パス>` | 使う Python を固定する（`python.exe` か環境のフォルダ。`python_path.txt` に保存） |
| `setup.bat repair` | `.venv` だけを作り直す（確認あり） |
| `setup.bat --cpu` | NVIDIA の GPU があっても CPU 版の PyTorch で作る |

**使う Python の順番**：`python_path.txt` → `.venv`（CellCounter フォルダ）→ conda の `cellpose` 環境 → `py` → `python`。この中で、Cellpose と PySide6 の両方が入っている最初の Python を使います。CellCounter.bat が探さない場所の環境（名前が `cellpose` 以外の conda 環境など）を使うときは、`setup.bat use <パス>` で `python_path.txt` に書いておきます。

**AMD の GPU**（試験的）：`setup.bat` は CPU 版の PyTorch を入れます。AMD の GPU を使う場合は、[AMD の公式手順](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) で ROCm 版の PyTorch を入れてください（対応 GPU は限られます。pip は `.venv\Scripts\python.exe -m pip` として実行）。Cellpose での動作は確認していません。

起動しない・すぐ閉じる場合は、コマンドプロンプトで `CellCounter.bat debug` を実行するとエラー内容が表示されます。環境の確認は `setup.bat check`（または `python -m cellcounter info`）で行えます。

---

## GUI の使い方

![CellCounter のメイン画面](docs/images/main-window.png)

1. **画像フォルダ** を指定します（フォルダをウィンドウにドラッグ＆ドロップしても指定できます）。
2. 必要に応じて **出力フォルダ** を指定します（空欄なら `画像フォルダ/results`）。
3. モデル・推論パラメータ・境界細胞除去・出力を設定します（設定は次回起動時にも残ります）。
4. **開始** を押します。結果は 1 枚ずつ一覧に追加され、選択した画像のオーバーレイが右側に表示されます（ダブルクリックで原寸表示）。
5. **停止** を押すと、処理中の画像が終わったところで止まります。もう一度押すと **強制停止** します。

「設定を読み込む…」から以前の出力フォルダの `settings.json` を選ぶと、そのときと同じ条件を復元できます。「推論パラメータを既定値に戻す」は直径・flow_threshold・cellprob_threshold・正規化・niter・最小サイズだけを、「すべて初期値に戻す」はフォルダ以外のすべての設定を既定値に戻します。

GUI の前回の設定は、このフォルダ直下の `gui_settings.json` に保存されます（Git の管理対象外）。AppData などフォルダの外には何も書き込まないので、フォルダを削除すれば完全に消えます。

### 設定項目

| 項目 | 既定値 | 説明 |
|---|---|---|
| モデル | 空欄 | 空欄なら Cellpose の既定モデル（v4 では Cellpose‑SAM）。学習済みのカスタムモデルも、ファイルのパスか `~/.cellpose/models` にあるモデルの名前で指定できます（[再学習モデルの作り方](#再学習モデルの作り方)） |
| GPU を使う | ON | CUDA / Apple MPS が使えない環境では自動的に CPU で実行します |
| 直径 (px) | 自動 | 細胞の大きさの目安。Cellpose‑SAM では通常は自動のままで構いません |
| flow_threshold | 0.4 | 大きくすると検出数が増えます（形の崩れたマスクも許容されます） |
| cellprob_threshold | 0.0 | 小さくすると暗い細胞も検出されます（-6〜6） |
| 正規化 (パーセンタイル) | 1.0 〜 99.0 | この範囲の明るさを 0〜1 に揃えてから推論します（Cellpose GUI の norm percentiles）。明るいゴミや死細胞が多い画像では上限を下げると改善することがあります |
| niter | 自動 | 輪郭を作る計算の反復回数（Cellpose GUI の niter dynamics）。細長い細胞で輪郭が途切れる・1 つの細胞が分割される場合は 2000 などに増やします |
| 最小サイズ (px) | 15 | 面積がこのピクセル数より小さいマスクを除去します（Cellpose の `min_size`。Cellpose GUI には表示されず 15 固定）。小さなゴミが細胞として数えられる場合は上げます |
| 境界細胞除去 | ON（上・左） | 指定した端から「マージン」px 以内にかかる細胞を除外します。上・左だけを除外する方式は、視野をまたいで同じ細胞を二重に数えないための計数枠の考え方です |
| マージン (px) | 2 | Cellpose は端から 1〜2px 内側に輪郭を作るため、2 を推奨します |
| オーバーレイの背景 | グレースケール | 「元の色」も選べます。位相差・明視野はグレースケールのほうが輪郭が見やすく、蛍光など色に意味がある画像は「元の色」が向いています（CLI では `--overlay-background color`） |
| ピクセルサイズ | 未設定 | 設定すると面積を µm² でも出力します |

---

## CLI の使い方

```bat
cellcounter run D:\data\exp01                       :: 出力は D:\data\exp01\results
cellcounter run D:\data\exp01 D:\out --edges top,left --edge-margin 2
cellcounter run D:\data\exp02 --config D:\data\exp01\results\settings.json   :: exp01 と同じ条件で実行
cellcounter run D:\data\exp01 --cpu --no-overlay --save-masks --pixel-size 0.325
cellcounter run D:\data\exp01 --norm-percentile 1 98 --niter 2000         :: 正規化と niter を指定
```

`pip install -e .` をしていない場合は `python -m cellcounter run ...` を使います（`src` を `PYTHONPATH` に追加してください）。
終了コードは、成功なら 0、一部の画像でエラーがあれば 2、致命的なエラーなら 1 です。

---

## 出力ファイル

| ファイル | 内容 |
|---|---|
| `image_summary.csv` | 画像ごとの集計（下記）。1 枚処理するたびに追記されます。v1 の `cells.csv` に相当（列名も同じ） |
| `cell_measurements.csv` | 細胞ごとの計測（下記） |
| `{name}_overlay.png` | 輪郭オーバーレイ。**緑 = 採用 / 赤 = 境界除去** |
| `{name}_cp_masks.png` | ラベル画像（16bit。65535 個を超える場合は `.tif`） |
| `{name}_seg.npy` | Cellpose の画面で開いて確認・修正できるファイル（「未確認」の目印付き。直して保存すると学習の正解に使える）。同じ名前の確認済みのファイル（目印のないもの）がすでにあれば、上書きしません |
| `settings.json` | 実行記録（設定、Cellpose / PyTorch のバージョン、デバイス、開始・終了時刻、状態、件数） |

`image_summary.csv` が Excel で開かれていて書き込めないときは、`image_summary_YYYYMMDD_HHMMSS.csv` という名前で保存します。CSV は UTF‑8（BOM 付き）なので、Excel で開いても日本語のファイル名が文字化けしません。

### image_summary.csv（画像ごとの集計）

| 列 | 内容 |
|---|---|
| FileName | 画像ファイル名 |
| CellCount | Cellpose が検出した細胞数 |
| FilteredCellCount | 境界細胞を除去したあとの細胞数（v1 と同じ列名） |
| EdgeRemovedCount | 境界細胞として除去した数 |
| MeanArea_px / MedianArea_px | 採用した細胞の面積の平均・中央値 |
| Seconds | 処理時間 |
| Error | エラーの内容（正常なら空欄） |

### cell_measurements.csv

`FileName, Label, Area_px, Area_um2, CentroidY, CentroidX, MeanIntensity, EdgeRemoved`
（Label は `_cp_masks` のラベル番号に対応します。EdgeRemoved が 1 の行は境界除去された細胞です）

---

## 再学習モデルの作り方

Cellpose の既定のモデル（Cellpose 4.2 以降は `cpsam_v2`、それより前は `cpsam`）で数え間違いが多い画像は、**自分たちの画像で輪郭を確認・修正したデータを学習させた（ファインチューニングした）モデル** を作ると改善します。
GUI の **「学習（モデルを作る・評価する）」タブ** で、上から順に進めます。人の作業は「Cellpose の画面で輪郭を直して保存する」だけで、ほかはボタン 1 つずつです。

学習（③）には NVIDIA の GPU（CUDA 版 PyTorch）がある PC を使ってください。CPU でも動きますが、非常に時間がかかります。

### 手順

![学習タブ](docs/images/train-tab.png)

**① 下書きを作る（任意）**：正解の輪郭（画像と同じフォルダの `<名前>_seg.npy`）を作る作業を、直すだけで済むようにします。

1. 学習に使いたい画像だけ（目安 10〜30 枚）を 1 つのフォルダに入れ、「画像フォルダ」と、下書きを入れる「書き出し先」を選んで **「1. 書き出す」**。フォルダの画像をすべて、今のモデル（解析タブのモデルと設定）で輪郭を描いて書き出します（50 枚を超えるときは確認が出ます）
2. **「2. Cellpose で開いて直す」**（書き出しが終わると押せます）。最初の下書きが Cellpose の画面で開くので、間違っている所を直して **Ctrl + S** で保存し、**← →** キーで次の画像へ進みます
3. 全部の画像を保存したら②へ

**Cellpose で一から輪郭をなぞった画像がすでにあるなら、①は飛ばして②から始めます。**

![Cellpose で下書きを直す](docs/images/cellpose-draft.png)

| Cellpose の画面での操作 | やり方 |
|---|---|
| 輪郭を消す | 輪郭の上で **Ctrl + クリック** |
| 輪郭を足す | **右クリック** で描き始め、輪郭をなぞって始点に戻る |
| 保存 | **Ctrl + S**（直す所がなくても、確認した画像は必ず保存。← → キーで次の画像へ） |

下書きや、解析タブの「Cellpose で確認・修正できるファイル (_seg.npy)」で出したファイルには「未確認」の目印が付いています。Cellpose の画面で保存すると目印が消えます。**目印が残っている（人が確認していない）ファイルは、学習にも評価にも使いません**（モデル自身の答えで学習しても良くならないため）。

数える・数えないの基準（浮遊細胞・死細胞・ゴミ・重なった細胞）は、輪郭を描く人の間でそろえてください。モデルはその基準をそのまま覚えます。

**② 学習用に整理する**：①の書き出し先（または Cellpose でなぞった画像のフォルダ）を「正解付きフォルダ」に、新しく作る学習用フォルダを指定して「整理する」。①から続けた場合は、正解付きフォルダは自動で入ります。確認済みの画像だけを集め、学習用（`train`）と、学習に使わないテスト用（`test`、既定 2 割）に分けます。分け方はファイル名で決まるので、何度実行しても同じです。

**評価用の画像を別に用意している場合**は、②の「テストの割合」を **0** にして全部を学習に使い、④の「評価する画像のフォルダ」にその評価用フォルダを指定します。評価用の画像は、②で選ぶフォルダ（サブフォルダを含む）に入れないでください（学習にも使われてしまいます）。`学習用フォルダ\test` には入れないでください（②を実行し直すと消えます）。③の前に「テスト用の画像が 0 枚」と警告が出ますが、そのまま進めて構いません。④では、③の学習用フォルダ（`train`）の画像と評価用の画像を画素で比べ、同じ画像があれば「学習に使った画像が 〇 枚含まれています」と表示します（ファイル名が違っても見つけます。評価は止めません）。

**③ 学習する**：Cellpose の学習画面（train settings）と同じ項目を設定して「学習する」。
- initial model：学習の出発点。組み込みモデル（既定はインストールされた Cellpose の既定。4.2 以降は `cpsam_v2`。`cpsam` も選べます）と `~/.cellpose/models` にあるモデルから選びます。一覧にないモデルは「参照…」で選べます
- learning_rate（既定 1e-05）、weight_decay（既定 0.1）、n_epochs（既定 100）
- model_name：できるモデルの名前。既定は Cellpose と同じ `cp4_日付_時刻`。分かりやすい名前に変えてかまいません

学習に使う画像の一覧（ファイル名と輪郭の数）が下に出るので、確かめてから始めてください。数値でない・0 以下などの入力は、始める前にエラーになります。GPU がない・学習用の画像が 10 枚未満・テスト用の画像が 0 枚のときは、始める前に警告が出ます。できたモデルは `~/.cellpose/models` にコピーされ、**名前だけで使えます**（同じ名前のモデルがあるときは上書きせずに止まります）。進み具合はログに出ます。「停止」で止められます。

![評価結果](docs/images/evaluation.png)

**④ 評価する**：画像をモデルで数え、**正解の個数と並べて表示** します（画像ごとの 正解・モデル・差（個数と %）、最後に合計と評価の指標）。比較用のモデル（既定は Cellpose の既定のモデル。例：`cpsam_v2`）を 1 つ追加できます。②のテスト用フォルダ（`学習用フォルダ\test`）か、別に用意した評価用のフォルダ（画像と同じフォルダに `<名前>_seg.npy` または `<名前>_masks.tif`）を使うと、学習に使っていない画像で確かめられます。学習しなくても、評価する画像のフォルダとモデルを選ぶだけで使えます。正解は、画像と同じフォルダの `_seg.npy` / `_masks.tif` か、「正解の個数」の CSV（下の「正解が画像ごとの個数だけの場合」）です。

- 差 = モデル − 正解（＋ は数え過ぎ、− は数え漏れ）。合否の判定はしません。どこまでの差を許すかは、使う目的に合わせて決めてください
- 合計の下に、モデルごとの評価の指標を出します（表の指標名にマウスを重ねると説明が出ます）。y = 正解（手動）、ŷ = モデル（自動）、n = 画像の枚数です。一つの指標だけでなく、組み合わせて判断してください

  | 見るもの | 指標 | 計算 | 読み方 |
  |---|---|---|---|
  | 誤差の大きさ | RMSE（個） | √( Σ(y − ŷ)² / n ) | 何個ずれているか。大きな外れが強く効く |
  | 誤差の大きさ | RMSPE（%） | √( Σ PE² / n )、PE = (ŷ − y) / y | 何 % ずれているか |
  | 系統的な偏り | 平均 PE（%） | Σ PE / n | ＋ は数え過ぎ、− は数え漏れ（少なく数える）の傾向 |
  | 系統的な偏り | 傾き（切片 0） | Σ y·ŷ / Σ y² | 横軸 正解・縦軸 モデルの、原点を通る直線の傾き。1 なら比例して一致、1 より大きいと数え過ぎ |
  | 画像間の安定性 | PE の SD（%） | √( Σ (PE − 平均 PE)² / n ) | 特定の画像で誤差が大きくなっていないか。RMSPE² = 平均 PE² + SD² |
  | 直線的な追従性 | R²（切片 0） | 1 − Σ(ŷ − 傾き·y)² / Σ ŷ² | 原点を通る直線への当てはまり。Excel の散布図の近似曲線で「切片 = 0」にしたときの R² と同じ |

  - PE の符号は「差」（モデル − 正解）と同じです（＋ は数え過ぎ）。2.3.0 では PE = (y − ŷ) / y で、平均 PE の符号が逆でした（RMSPE と PE の SD は同じ値）
  - 正解が 0 個の画像は PE が計算できないので、RMSPE・平均 PE・PE の SD から除きます（RMSE・傾き・R² には入れます）。除いた枚数は表の下に出ます
- 結果は `評価する画像のフォルダ\evaluation\` に保存します：`evaluation.csv`（画像ごと）、`evaluation_summary.csv`（合計と指標。列 `RMSE`, `RMSPE_pct`, `MeanPE_pct`, `SDPE_pct`, `Slope0`, `R2_0`, `PE_Images` = PE を計算した枚数）、輪郭の重ね画像（`<名前>__truth.png` = 正解、`<名前>__<モデル>.png` = モデル）。表の行をダブルクリックすると重ね画像を開きます。表の列の幅は見出しの境目のドラッグで変えられます（境目のダブルクリックでその列を内容に合わせ、見出しの右クリックで全部の列を内容に合わせ直します。解析タブの結果の表と③の画像の一覧も同じ）。左の設定と右の表・ログの境目もドラッグで動かせます（解析タブも同じ）
- 学習に使った画像（③の学習用フォルダの `train`。評価するフォルダが `学習用フォルダ\test` なら隣の `train`）と画素が同じ画像が評価用にあると、表の上に赤字で「学習に使った画像が 〇 枚含まれています」と出ます。その画像では実際より良い数字が出るので、評価用から外してください

**正解が画像ごとの個数だけの場合（輪郭がない）**：手で数えた個数の表などがあるときは、「正解の個数（任意）」にその CSV を指定します。「評価する画像のフォルダ」には画像だけのフォルダを選べます（`_seg.npy` や `_masks.tif` は要りません）。表・指標・CSV の結果は輪郭のときと同じです。

```csv
ファイル名,個数
sample_01.tif,61
sample_03.tif,50
sample_04,54
```

- 1 行目は見出し。1 列目 = 画像のファイル名、2 列目 = 個数です。見出しが `file` / `filename` / `image` / `画像` / `ファイル名` と `count` / `n` / `個数` / `細胞数` / `正解` などなら、列の順や、ほかの列（メモなど）があっても構いません。見出しの行がなく、1 行目から数字が入っていても読めます
- ファイル名は大文字小文字を区別しません。拡張子は省略できます。フォルダ名が付いていても、ファイル名だけで照合します
- Excel では「CSV UTF-8（コンマ区切り）」か「CSV（コンマ区切り）」で保存します（どちらの文字コードでも読めます）。タブ区切りでも構いません
- 指定すると、輪郭のファイルがあっても CSV の個数を正解にします。CSV に行のない画像は対象外、画像のない行はログに名前が出ます。同じ画像の行が 2 つある・個数が数字でない・負の値のときは、行番号を付けてエラーになります。整数でない個数（例：2 人の平均）はそのまま使います
- 正解の重ね画像はありません（モデルの重ね画像は出ます）。モデルは画像全体の細胞を数えます（境界細胞は除きません）。手で数えたときに画像の端の細胞を数えない決まりがあった場合は、その分モデルが多めに出ます

**できたモデルを使う**：解析タブの「モデル」欄に **名前だけ**（例 `msc_261217`）を書きます（`~/.cellpose/models` から探します）。ファイルのパスでも構いません。ほかの PC で使うときは、モデルのファイル（約 1.2 GB）をその PC の `~/.cellpose/models` にコピーします。

### コマンドで行う場合（開発者向け）

GUI の学習タブと同じ処理を CLI でも実行できます。

```bat
cellcounter export-train D:\data\exp01 D:\retrain\export01                 :: ① 下書きの書き出し（フォルダの画像をすべて）
cellcounter collect-train D:\retrain\export01 --out D:\retrain\set01       :: ② 学習用に整理（--test-fraction 0.2、フォルダは複数可）
cellcounter train D:\retrain\set01 --name msc_261217                       :: ③ 学習（--base-model cpsam_v2 --epochs 100 --learning-rate 1e-5 --weight-decay 0.1。--name 省略時は cp4_日付_時刻）
cellcounter evaluate D:\retrain\set01\test --model msc_261217 --compare cpsam_v2   :: ④ 評価
```

- `train` は `python -m cellpose --train` を実行します。`--dry-run` でコマンドを表示するだけ、`--no-install` で `~/.cellpose/models` へのコピーを省略、`--cpu` で GPU を使わない。設定と実行したコマンドは `<学習用フォルダ>\train_<モデル名>.json` に残ります
- `evaluate` は、評価するフォルダが `学習用フォルダ\test` なら隣の `train` と比べて、学習に使った画像が混ざっていないか調べます。別に用意した評価用フォルダのときは `--train-dir D:\retrain\set01` を付けます
- 正解が画像ごとの個数だけのときは `--truth-csv D:\eval\counts.csv` を付けます（形式は④の「正解が画像ごとの個数だけの場合」）
- `export-train` / `evaluate` は `--config settings.json`（解析結果の settings.json も可）で推論の設定を指定できます
- 処理の本体は `src/cellcounter/training.py`（GUI は `gui/train_tab.py` から子プロセス `gui/worker.py` 経由で呼ぶ）

---

## 構成

```
CellCounter/
├── CellCounter.bat          GUI ランチャー
├── setup.bat                環境づくり（処理本体は tools/setup_env.py）
├── tools/setup_env.py       使える Python の探索・.venv の作成
├── tools/setup_text/        setup.bat が表示する案内文
├── pyproject.toml
├── src/cellcounter/
│   ├── analysis.py          境界除去・計測・輪郭・オーバーレイ（numpy のみ）
│   ├── imagefile.py         画像の読み書き（Unicode パス対応）
│   ├── segmenter.py         Cellpose ラッパー・環境チェック
│   ├── pipeline.py          バッチ処理本体（GUI と CLI で共通）
│   ├── training.py          再学習（下書きの書き出し・学習用フォルダ・学習・評価）
│   ├── config.py            設定（dataclass ⇔ JSON）
│   ├── cli.py               cellcounter run / info / gui / export-train / collect-train / train / evaluate
│   └── gui/
│       ├── app.py           PySide6 GUI（解析タブ）
│       ├── train_tab.py     学習タブ（① 書き出し ② 整理 ③ 学習 ④ 評価）
│       └── worker.py        解析用の子プロセス（GUI が固まらず、即時停止も可能）
└── tests/
    ├── test_core.py         Cellpose 不要のテスト（スタブモデルで処理全体を確認）
    └── test_setup.py        setup.bat の判断（既存の環境を変えないこと など）
```

テスト: `python -m pytest` または `python tests/test_core.py`

## リリース手順（開発者向け）

バージョンは `src/cellcounter/__init__.py` の `__version__` の 1 か所で管理しています（`pyproject.toml` はここから読み取ります）。

1. `__version__` を新しい番号（例: `"2.0.1"`）に変更してコミット
2. 同じ番号のタグを付けて push（例: `git tag v2.0.1` → `git push origin v2.0.1`）
3. GitHub Actions がテスト後に Releases へ zip とリリースノートを公開します。タグと `__version__` が一致しないときは中止されます

GitHub Actions のテストは、このリリースのとき（タグの push）にだけ自動で動きます。ブランチへの push や PR では動きません。リリース前に確かめたいときは、Actions の「Test」から「Run workflow」で手動実行できます（手元では `python -m pytest`）。

## 注意

- 対応している画像は 2D の tif / png / jpg / bmp（グレースケール・RGB・2ch）です。Z スタックとタイムラプスには対応していません。
- Cellpose のライセンスにも従ってください。

## ライセンス

MIT — 開発: BPSE-Lab
