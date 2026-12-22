"""コマンドライン:  cellcounter run / info / gui / export-train / collect-train / train / evaluate"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cellcounter", description="Cellpose による細胞カウント")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("gui", help="GUI を起動（引数なしでも GUI）")
    sub.add_parser("info", help="Python / Cellpose / GPU の環境チェック")

    r = sub.add_parser("run", help="フォルダ内の画像を一括解析")
    r.add_argument("input_dir")
    r.add_argument("output_dir", nargs="?", default="", help="省略時は <input_dir>/results")
    r.add_argument("--config", help="設定 JSON（前回の settings.json も可）")
    r.add_argument("--model", dest="model_path")
    r.add_argument("--cpu", action="store_true", help="GPU を使わない")
    r.add_argument("--diameter", type=float)
    r.add_argument("--flow-threshold", type=float)
    r.add_argument("--cellprob-threshold", type=float)
    r.add_argument("--min-size", type=int)
    r.add_argument("--norm-percentile", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="正規化のパーセンタイル（既定 1 99）")
    r.add_argument("--niter", type=int, help="輪郭計算の反復回数（0 = 自動）。細長い細胞では 2000 など")
    r.add_argument("--edges", help="除去する端（例: top,left）。none で無効")
    r.add_argument("--edge-margin", type=int)
    r.add_argument("--no-overlay", action="store_true")
    r.add_argument("--overlay-background", choices=["gray", "color"],
                   help="オーバーレイの背景（gray = グレースケール [既定] / color = 元の色）")
    r.add_argument("--save-masks", action="store_true")
    r.add_argument("--save-seg", action="store_true")
    r.add_argument("--pixel-size", type=float, dest="pixel_size_um", help="µm/px")

    # ---- 再学習（README「再学習モデルの作り方」）
    e = sub.add_parser("export-train", help="再学習用に、画像と今のモデルの結果（下書きの _seg.npy）を書き出す")
    e.add_argument("input_dir", help="画像フォルダ")
    e.add_argument("output_dir", help="書き出し先（Cellpose の GUI で直すフォルダ）")
    e.add_argument("--config", help="推論の設定 JSON（解析結果の settings.json も可）")
    e.add_argument("--model", dest="model_path", help="下書きを作るモデル（省略すると Cellpose の既定。4.2 以降は cpsam_v2）")
    e.add_argument("--cpu", action="store_true", help="GPU を使わない")
    e.add_argument("--diameter", type=float)

    c = sub.add_parser("collect-train", help="Cellpose の GUI で直して保存した画像を集めて学習用フォルダを作る")
    c.add_argument("dirs", nargs="+", help="export-train の書き出し先（複数可）")
    c.add_argument("--out", required=True, help="学習用フォルダ（train/ と test/ を作る）")
    c.add_argument("--test-fraction", type=float, default=0.2, help="test に回す割合（既定 0.2）")

    t = sub.add_parser("train", help="学習用フォルダで Cellpose を再学習する（python -m cellpose --train）")
    t.add_argument("train_dir", help="collect-train で作った学習用フォルダ")
    t.add_argument("--name", dest="model_name", help="できるモデルの名前（省略すると cp4_YYYYMMDD_HHMMSS）")
    t.add_argument("--base-model", help="学習の出発点（既定は Cellpose の既定。4.2 以降は cpsam_v2。cpsam、~/.cellpose/models にあるモデルの名前、またはパス）")
    t.add_argument("--epochs", type=int, dest="n_epochs", help="エポック数（既定 100）")
    t.add_argument("--learning-rate", type=float, help="学習率（既定 1e-5）")
    t.add_argument("--weight-decay", type=float, help="既定 0.1")
    t.add_argument("--batch-size", type=int, dest="train_batch_size", help="既定 1")
    t.add_argument("--min-train-masks", type=int, help="マスクがこれより少ない画像は使わない（既定 1）")
    t.add_argument("--cpu", action="store_true", help="GPU を使わない（非常に遅い）")
    t.add_argument("--no-install", action="store_true",
                   help="できたモデルを ~/.cellpose/models にコピーしない")
    t.add_argument("--dry-run", action="store_true", help="学習のコマンドを表示するだけ")

    v = sub.add_parser("evaluate", help="画像をモデルで数え、正解の個数（輪郭のファイルか、個数の CSV）と比べる")
    v.add_argument("test_dir", help="評価する画像のフォルダ。正解は同じフォルダの <名前>_seg.npy / <名前>_masks.tif か、--truth-csv")
    v.add_argument("--model", default="", help="評価するモデル（省略すると Cellpose の既定。4.2 以降は cpsam_v2）")
    v.add_argument("--compare", help="比較用のモデル（任意。例: cpsam_v2）")
    v.add_argument("--config", help="推論の設定 JSON（解析結果の settings.json も可）")
    v.add_argument("--cpu", action="store_true")
    v.add_argument("--out", help="結果の保存先フォルダ（既定 <test_dir>/evaluation）")
    v.add_argument("--no-overlay", action="store_true", help="輪郭の重ね画像を保存しない")
    v.add_argument("--train-dir", action="append", default=[],
                   help="学習に使った画像のフォルダ（学習用フォルダか、その train）。評価用に混ざっていないか調べる。"
                        "test_dir が「学習用フォルダ\\test」なら省略可。複数指定可")
    v.add_argument("--truth-csv", help="正解の個数のファイル（CSV。1 列目 = 画像のファイル名、2 列目 = 個数）。"
                                       "輪郭がなく、画像ごとの個数だけがあるとき。指定すると輪郭のファイルより優先")
    return p


def _train_settings_from_args(a):
    from .config import TrainSettings

    from .training import default_model_name

    ts = TrainSettings(train_dir=a.train_dir, model_name=a.model_name or default_model_name())
    for k in ("base_model", "n_epochs", "learning_rate", "weight_decay", "train_batch_size", "min_train_masks"):
        v = getattr(a, k)
        if v is not None:
            setattr(ts, k, v)
    ts.use_gpu = not a.cpu
    ts.install = not a.no_install
    return ts


def _cmd_export_train(a) -> int:
    from .training import export_training

    s = Settings.load(Path(a.config)) if a.config else Settings()
    s.input_dir = a.input_dir
    if a.model_path is not None:
        s.model_path = a.model_path
    if a.diameter is not None:
        s.diameter = a.diameter
    if a.cpu:
        s.use_gpu = False
    res = export_training(s, a.output_dir)
    print(f"\n{len(res['written'])} 枚を書き出しました: {res['out']}")
    if res["kept"]:
        print(f"  確認済みのため上書きしなかった画像: {', '.join(res['kept'])}")
    print("次に Cellpose の GUI（python -m cellpose）で開いて直し、Ctrl+S で保存してください（手順は HOWTO.txt）")
    return 0


def _cmd_collect_train(a) -> int:
    from .training import collect_training

    res = collect_training(a.dirs, a.out, a.test_fraction)
    print(f"学習用 {res['n_train']} 枚、テスト用 {res['n_test']} 枚を集めました: {res['out']}")
    if res["n_prefill"]:
        print(f"  まだ保存していない（下書きのままの）画像 {res['n_prefill']} 枚は使いません")
    if res["missing_image"]:
        print(f"  画像が見つからない _seg.npy: {', '.join(res['missing_image'])}")
    if res["no_masks"]:
        print(f"  マスクが 1 つもない画像（学習では使われません）: {', '.join(res['no_masks'])}")
    from .segmenter import default_cellpose_model

    base = f" --base-model {res['base_model']}" if res["base_model"] and res["base_model"] != default_cellpose_model() else ""
    print(f"\n次のコマンドで学習します:\n  cellcounter train \"{res['out']}\" --name <モデル名>{base}")
    return 0


def _cmd_train(a) -> int:
    import subprocess

    from .training import run_training, train_command

    ts = _train_settings_from_args(a)
    if a.dry_run:
        print(subprocess.list2cmdline(train_command(ts)))
        return 0
    model = run_training(ts, log=lambda m: print(m, flush=True))
    print(f"\n完了: {model}")
    print(f"評価: cellcounter evaluate \"{Path(ts.train_dir) / 'test'}\" --model {ts.model_name} --compare {ts.base_model}")
    return 0


def _cmd_evaluate(a) -> int:
    from .training import TruthCsvError, evaluate_models, fmt_count

    s = Settings.load(Path(a.config)) if a.config else Settings()
    if a.cpu:
        s.use_gpu = False
    models = [a.model] + ([a.compare] if a.compare is not None else [])
    try:
        res = evaluate_models(a.test_dir, models, s, out_dir=a.out, save_overlay=not a.no_overlay,
                              log=lambda m: print(m, flush=True), train_dirs=a.train_dir,
                              truth_csv=a.truth_csv)
    except TruthCsvError as e:
        print(f"正解の個数のファイルの誤り: {e}", file=sys.stderr)
        return 2
    print("\n合計（差 = モデル − 正解）")
    for r in res["summaries"]:
        pct = f"{r['Diff_pct']:+.1f}%" if r["Diff_pct"] != "" else "-"
        print(f"  {r['Model']}: {r['Images']} 枚, 正解 {fmt_count(r['TrueTotal'])} 個 / モデル {r['PredTotal']} 個"
              f"（差 {fmt_count(r['Diff'], True)} 個, {pct}）, {r['Seconds']} 秒")
        f = lambda k, unit="": f"{r[k]}{unit}" if r[k] != "" else "-"  # noqa: E731
        print(f"    RMSE {f('RMSE')} 個, RMSPE {f('RMSPE_pct', '%')}, 平均 PE {f('MeanPE_pct', '%')}, "
              f"PE の SD {f('SDPE_pct', '%')}, 傾き（切片 0）{f('Slope0')}, R²（切片 0）{f('R2_0')}")
        if r["PE_Images"] < r["Images"]:
            print(f"    正解が 0 個の画像 {r['Images'] - r['PE_Images']} 枚は RMSPE・平均 PE・PE の SD から除外")
    print("PE = (モデル − 正解) / 正解（＋ は数え過ぎ）。詳しくは README の④")
    if res["overlap"]:
        print(f"注意: 学習に使った画像が {len(res['overlap'])} 枚含まれています（その画像では実際より良い数字が出ます）")
    print(f"結果: {res['out_dir']}（evaluation.csv, evaluation_summary.csv, 輪郭の重ね画像）")
    return 0


def _settings_from_args(a) -> Settings:
    s = Settings.load(Path(a.config)) if a.config else Settings()
    s.input_dir = a.input_dir
    s.output_dir = a.output_dir or (s.output_dir if a.config else "")
    for k in ("model_path", "diameter", "flow_threshold", "cellprob_threshold", "min_size",
              "niter", "edge_margin", "pixel_size_um"):
        v = getattr(a, k)
        if v is not None:
            setattr(s, k, v)
    if a.norm_percentile is not None:
        s.norm_percentile_low, s.norm_percentile_high = a.norm_percentile
    if a.cpu:
        s.use_gpu = False
    if a.edges is not None:
        if a.edges.lower() in ("none", ""):
            s.edge_filter = False
        else:
            s.edge_filter = True
            s.edges = [e.strip() for e in a.edges.split(",") if e.strip()]
    if a.no_overlay:
        s.save_overlay = False
    if a.overlay_background:
        s.overlay_background = a.overlay_background
    if a.save_masks:
        s.save_masks = True
    if a.save_seg:
        s.save_seg = True
    return s


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd in (None, "gui"):
        from .gui.app import main as gui_main

        return gui_main()

    from .segmenter import environment_info

    if args.cmd == "info":
        print(json.dumps(environment_info(), ensure_ascii=False, indent=2))
        return 0

    handlers = {"export-train": _cmd_export_train, "collect-train": _cmd_collect_train,
                "train": _cmd_train, "evaluate": _cmd_evaluate}
    if args.cmd in handlers:
        try:
            return handlers[args.cmd](args)
        except KeyboardInterrupt:
            print("\n中断しました")
            return 130
        except Exception as e:
            print(f"エラー: {e}", file=sys.stderr)
            return 1

    from .pipeline import run_batch

    s = _settings_from_args(args)

    def emit(kind, **d):
        if kind == "log":
            print(d["message"], flush=True)
        elif kind == "result":
            r = d["row"]
            if not r.get("Error"):
                print(f"  → {r['CellCount']} 個（境界除去後 {r['FilteredCellCount']} 個） {r['Seconds']} 秒")
        elif kind == "finished":
            sm = d["summary"]
            print(f"\n完了: {sm['processed']}/{sm['total']} 枚, エラー {sm['errors']} 件, {sm['seconds']} 秒")
            print(f"結果: {sm['summary_csv']}")

    try:
        summary = run_batch(s, emit, env_info=environment_info())
    except KeyboardInterrupt:
        print("\n中断しました（ここまでの結果は CSV に保存済み）")
        return 130
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
