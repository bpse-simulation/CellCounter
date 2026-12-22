"""Cellpose の再学習（ファインチューニング）と、モデルの評価。

流れ（推奨の手順。README の「再学習モデルの作り方」も参照）:
1. export_training（cellcounter export-train）:
   今のモデルで推論し、画像と、その結果を下書きとして入れた <名前>_seg.npy を書き出す。
   下書きには目印（PREFILL_KEY）を付ける。
2. 利用者が Cellpose の GUI（python -m cellpose）で画像を開いてマスクを直し、Ctrl+S で保存する。
   保存すると _seg.npy が上書きされ、目印が消える（＝人が確認した画像）。
3. collect_training（cellcounter collect-train）:
   目印が消えた画像だけを集め、Cellpose の学習用フォルダ（train/ と test/。
   <名前>.<拡張子> と <名前>_masks.tif）を作る。下書きのままの画像は使わない
   （自分の予測で学習しても良くならないため）。
4. run_training（cellcounter train）: python -m cellpose --train を子プロセスで実行する。
   できたモデルは <学習用フォルダ>/train/models/<名前>。~/.cellpose/models にもコピーして名前だけで使えるようにする。
5. evaluate_models（cellcounter evaluate）: 正解付きの画像（test/ や、Cellpose で輪郭を描いたフォルダ）を
   モデルで数え、正解の個数と比べる（個数だけ。合否の判定はしない）。

GUI の「学習」タブ（gui/app.py）も、同じ関数を子プロセス（gui/worker.py）から呼ぶ。
Cellpose がなくても動く部分（振り分け・目印の判定・マスクの変換・評価の集計）は、テストで確認している。
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import tifffile

from . import __version__
from .analysis import count_cells, outlines, relabel_sequential
from .config import Settings, TrainSettings
from .imagefile import list_images, read_image

Log = Callable[[str], None]

PREFILL_KEY = "cellcounter_prefill"   # 下書きの目印。Cellpose の GUI で保存すると消える
INFO_FILE = "export_info.json"
HOWTO_FILE = "HOWTO.txt"
TRAIN_SET_FILE = "training_set.csv"
IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


# ---------------------------------------------------------------- 1. 書き出し
MANY_IMAGES = 50  # これを超えると、なぞる手間が大きいので GUI で確認する


def first_unconfirmed(folder: str | Path) -> Path | None:
    """フォルダで、まだ確認していない（目印の残った）最初の画像。全部確認済みなら最初の画像。

    「Cellpose で開いて直す」で、続きから始められるようにする。
    """
    d = Path(folder)
    if not d.is_dir():
        return None
    for seg in sorted(d.glob("*_seg.npy")):
        if is_prefill(seg):
            img = image_for(seg)
            if img is not None:
                return img
    imgs = list_images(d)
    return imgs[0] if imgs else None


def write_seg_npy(path: Path, masks: np.ndarray, image_path: Path, source: dict | None = None) -> None:
    """Cellpose の GUI で開ける _seg.npy（下書き）を書く。"""
    m = relabel_sequential(np.asarray(masks))
    m = m.astype(np.uint16 if m.max() < 2 ** 16 - 1 else np.uint32)
    dat = {
        "masks": m,
        "outlines": (outlines(m) * m).astype(m.dtype),
        "filename": str(image_path),
        "ismanual": np.zeros(int(m.max()), bool),
        PREFILL_KEY: True,
        "cellcounter_source": source or {},
    }
    np.save(str(path), dat, allow_pickle=True)


def load_seg(path: Path) -> dict:
    return np.load(str(path), allow_pickle=True).item()


def is_prefill(seg_path: Path) -> bool:
    """まだ人が確認していない（Cellpose の GUI で保存していない）下書きか。"""
    return bool(load_seg(seg_path).get(PREFILL_KEY, False))


def image_for(seg_path: Path) -> Path | None:
    """<名前>_seg.npy に対応する画像 <名前>.<拡張子>。"""
    base = seg_path.name[: -len("_seg.npy")]
    for ext in IMAGE_EXTS:
        for e in (ext, ext.upper()):
            p = seg_path.with_name(base + e)
            if p.is_file():
                return p
    return None


def export_training(s: Settings, out_dir: str | Path,
                    segmenter_factory: Callable | None = None, log: Log = print) -> dict:
    """s.input_dir の画像をすべて推論し、画像と下書きの _seg.npy を out_dir に書き出す。

    何枚使うかは、人が画像フォルダに入れる画像で決める（ここでは選ばない）。

    確認済み（目印のない）_seg.npy が既にある画像は上書きしない（直した分を守る）。
    """
    in_dir = Path(s.input_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"画像フォルダが見つかりません: {in_dir}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = list_images(in_dir)
    if not files:
        raise ValueError(f"対象画像がありません（tif / png / jpg / bmp）: {in_dir}")
    write_howto(out)

    if segmenter_factory is None:
        from .segmenter import CellposeSegmenter

        segmenter_factory = lambda st: CellposeSegmenter(st, log)  # noqa: E731
    segmenter = segmenter_factory(s)
    model_name = getattr(segmenter, "model_name", "")

    written, kept, stems = [], [], set()
    for i, src in enumerate(files):
        if src.stem.lower() in stems:
            log(f"  同じ名前の画像が既にあるので飛ばします: {src.name}")
            continue
        stems.add(src.stem.lower())
        dst = out / src.name
        seg = out / f"{src.stem}_seg.npy"
        if seg.exists() and not is_prefill(seg):
            log(f"[{i + 1}/{len(files)}] {src.name}: 確認済みの _seg.npy があるので上書きしません")
            kept.append(src.name)
            continue
        log(f"[{i + 1}/{len(files)}] {src.name}")
        masks, _ = segmenter.segment(read_image(src))
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        write_seg_npy(seg, masks, dst.resolve(), {"image": str(src), "model": model_name})
        written.append(src.name)

    info = {
        "app": "CellCounter", "app_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(in_dir.resolve()),
        "model_path": s.model_path or _default_model(),  # 学習の出発点にするモデル
        "model_name": model_name,
        "settings": s.to_dict(),
        "images": written + kept,
    }
    (out / INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out": out, "written": written, "kept": kept, "model_path": info["model_path"]}


# ---------------------------------------------------------------- 3. 学習用フォルダ
def split_score(name: str) -> float:
    """名前から決まる 0〜1 の値。何度実行しても同じ振り分けになる。"""
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:12], 16) / 16 ** 12


def assign_sets(names: Sequence[str], test_fraction: float) -> dict[str, str]:
    """各名前を "train" / "test" に分ける。2 枚以上あれば少なくとも 1 枚は test、少なくとも 1 枚は train。"""
    names = list(names)
    score = {n: split_score(n) for n in names}
    test = {n for n in names if score[n] < test_fraction}
    if test_fraction > 0 and not test and len(names) >= 2:
        test = {min(names, key=lambda n: score[n])}
    if names and len(test) == len(names):
        test.discard(max(names, key=lambda n: score[n]))
    return {n: ("test" if n in test else "train") for n in names}


def masks_to_tif(masks: np.ndarray, path: Path) -> np.ndarray:
    """ラベル画像を Cellpose の学習用 <名前>_masks.tif（uint16、多ければ uint32）で保存する。"""
    m = relabel_sequential(np.asarray(masks).squeeze())
    m = m.astype(np.uint16 if m.max() < 2 ** 16 else np.uint32)
    tifffile.imwrite(str(path), m, compression="zlib")
    return m


def collect_training(export_dirs: Sequence[str | Path], out_dir: str | Path,
                     test_fraction: float = 0.2, log: Log = print) -> dict:
    """GUI で確認・保存した画像だけを集めて、Cellpose の学習用フォルダ（train/ と test/）を作る。"""
    out = Path(out_dir).resolve()
    done, prefill, missing = [], [], []
    infos = []
    for d in export_dirs:
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(f"フォルダが見つかりません: {d}")
        if (d / INFO_FILE).exists():
            infos.append(json.loads((d / INFO_FILE).read_text(encoding="utf-8")))
        for seg in sorted(d.rglob("*_seg.npy")):
            if out in seg.resolve().parents:
                continue
            img = image_for(seg)
            if img is None:
                missing.append(seg.name)
            elif is_prefill(seg):
                prefill.append(seg.name)
            else:
                done.append((seg, img))
    if not done:
        raise ValueError(
            "Cellpose の GUI で保存した画像がありません。マスクを直して Ctrl+S で保存してから実行してください"
            f"（下書きのまま {len(prefill)} 枚）")

    names = [seg.name[: -len("_seg.npy")] for seg, _ in done]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"同じ名前の画像が複数のフォルダにあります: {', '.join(dup)}")
    sets = assign_sets(names, test_fraction)

    for sub in ("train", "test"):  # 前回の画像とマスクを消してから作り直す（models/ や評価結果は残す）
        if (out / sub).exists():
            for p in (out / sub).glob("*"):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    p.unlink()
    rows = []
    for (seg, img), base in zip(done, names):
        sub = sets[base]
        (out / sub).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img, out / sub / f"{base}{img.suffix}")
        m = masks_to_tif(load_seg(seg)["masks"], out / sub / f"{base}_masks.tif")
        rows.append({"name": base, "set": sub, "n_masks": int(m.max()), "source": str(seg.parent)})

    with open(out / TRAIN_SET_FILE, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "set", "n_masks", "source"])
        w.writeheader()
        w.writerows(rows)

    models = sorted({i.get("model_path") for i in infos if i.get("model_path")})
    return {
        "out": out,
        "n_train": sum(r["set"] == "train" for r in rows),
        "n_test": sum(r["set"] == "test" for r in rows),
        "n_prefill": len(prefill), "prefill": prefill, "missing_image": missing,
        "no_masks": [r["name"] for r in rows if r["n_masks"] < 1],
        "base_model": models[0] if models else None, "models": models,
    }


# ---------------------------------------------------------------- 4. 学習
def python_for_subprocess() -> str:
    """子プロセス用の python。GUI（pythonw.exe）から起動された場合は同じフォルダの python.exe を使う。"""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").is_file():
        return str(exe.parent / "python.exe")
    return sys.executable


def train_command(ts: TrainSettings, base_model: str | None = None, python: str | None = None) -> list[str]:
    """python -m cellpose --train の引数リスト。base_model は解決済みのモデル（パスまたは組み込み名）。"""
    root = Path(ts.train_dir)
    cmd = [python or python_for_subprocess(), "-m", "cellpose", "--train", "--verbose",
           "--dir", str(root / "train")]
    if ts.use_gpu:
        cmd.append("--use_gpu")
    if (root / "test").is_dir() and any((root / "test").glob("*_masks.tif")):
        cmd += ["--test_dir", str(root / "test")]
    model = base_model if base_model is not None else ts.base_model
    if model:
        cmd += ["--pretrained_model", model]
    cmd += ["--mask_filter", "_masks",
            "--n_epochs", str(ts.n_epochs),
            "--learning_rate", str(ts.learning_rate),
            "--weight_decay", str(ts.weight_decay),
            "--train_batch_size", str(ts.train_batch_size),
            "--min_train_masks", str(ts.min_train_masks),
            "--model_name_out", ts.model_name]
    return cmd


def trained_model_path(ts: TrainSettings) -> Path:
    """Cellpose が学習後にモデルを保存する場所（--dir の下の models/）。"""
    return Path(ts.train_dir) / "train" / "models" / ts.model_name


def default_model_name(now: datetime | None = None) -> str:
    """Cellpose の GUI と同じ形の自動のモデル名（cp4_YYYYMMDD_HHMMSS）。"""
    return f"cp4_{(now or datetime.now()):%Y%m%d_%H%M%S}"


def _default_model() -> str:
    from .segmenter import default_cellpose_model

    return default_cellpose_model()


def available_models(models_dir: Path | None = None) -> list[str]:
    """出発点に選べるモデル（Cellpose の GUI の initial model と同じ考え方）。

    組み込みモデル（インストールされた Cellpose で使えるもの。Cellpose の既定（4.2 以降は cpsam_v2）が先頭）と、
    ~/.cellpose/models にあるモデル（Cellpose の GUI の gui_models.txt に登録されたものを含む）。
    """
    from .segmenter import BUILTIN_MODELS, cellpose_builtin_models, cellpose_models_dir, default_cellpose_model

    builtins = cellpose_builtin_models()
    default = default_cellpose_model()
    try:
        import importlib.util
        has_dino = importlib.util.find_spec("dinov3") is not None
    except Exception:
        has_dino = False
    if not has_dino:  # cpdino は追加のパッケージ（dinov3）がないと使えない
        builtins = [m for m in builtins if not m.startswith("cpdino")]
    builtins = sorted(builtins, key=lambda m: m != default)  # 既定を先頭に（ほかは Cellpose と同じ順）

    d = models_dir or cellpose_models_dir()
    custom: list[str] = []
    if d.is_dir():
        listed = d / "gui_models.txt"
        names = [p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() not in (".txt", ".json", ".log")]
        if listed.is_file():
            names += [ln.strip() for ln in listed.read_text(encoding="utf-8", errors="replace").splitlines()]
        custom = sorted({n for n in names if n and (d / n).is_file()
                         and n not in BUILTIN_MODELS and n not in builtins and not n.startswith("cpdino")}, key=str.lower)
    return builtins + custom


def training_images(train_dir: str | Path) -> list[tuple[str, int]]:
    """学習に使う画像と輪郭の数（collect-train で作った train/ の中身）。"""
    root = Path(train_dir)
    rows = []
    csv_path = root / TRAIN_SET_FILE
    if csv_path.is_file():
        with open(csv_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("set") == "train" and (root / "train" / f"{r['name']}_masks.tif").is_file():
                    rows.append((r["name"], int(r["n_masks"])))
    if not rows:
        for m in sorted((root / "train").glob("*_masks.tif")):
            rows.append((m.name[: -len("_masks.tif")], count_cells(tifffile.imread(str(m)))))
    # Cellpose の画面と同じく、拡張子付きのファイル名で見せる
    imgs = {p.stem: p.name for p in (root / "train").iterdir()
            if p.suffix.lower() in IMAGE_EXTS and not p.stem.endswith(("_masks", "_flows"))} if (root / "train").is_dir() else {}
    return [(imgs.get(n, n), k) for n, k in rows]


def parse_train_params(learning_rate: str, weight_decay: str, n_epochs: str) -> tuple[float, float, int]:
    """画面の入力欄の文字を数値にする。数値でなければ、どの欄かが分かるエラーにする。"""
    vals = []
    for label, text, conv in (("learning_rate", learning_rate, float), ("weight_decay", weight_decay, float),
                              ("n_epochs", n_epochs, int)):
        try:
            vals.append(conv(str(text).strip()))
        except ValueError:
            kind = "整数" if conv is int else "数値"
            raise ValueError(f"{label} は{kind}で入力してください（入力: 「{text}」）") from None
    return vals[0], vals[1], vals[2]


def check_train_settings(ts: TrainSettings, models_dir: Path | None = None) -> None:
    """学習を始める前に分かる間違いを止める（何時間も学習してから失敗しないように）。"""
    from .segmenter import cellpose_models_dir

    if not ts.model_name or any(c in ts.model_name for c in '\\/:*?"<>| '):
        raise ValueError("model_name（モデル名）を指定してください（空白や \\ / : * ? \" < > | は使えません）")
    if not (isinstance(ts.learning_rate, (int, float)) and ts.learning_rate > 0):
        raise ValueError("learning_rate は 0 より大きい数にしてください（例 1e-05）")
    if not (isinstance(ts.weight_decay, (int, float)) and ts.weight_decay >= 0):
        raise ValueError("weight_decay は 0 以上の数にしてください（例 0.1）")
    if not (isinstance(ts.n_epochs, int) and ts.n_epochs >= 1):
        raise ValueError("n_epochs は 1 以上の整数にしてください（例 100）")
    train = Path(ts.train_dir) / "train"
    if not train.is_dir() or not any(train.glob("*_masks.tif")):
        raise FileNotFoundError(f"学習用の画像がありません: {train}（先に cellcounter collect-train を実行してください）")
    if ts.install:
        dst = (models_dir or cellpose_models_dir()) / ts.model_name
        if dst.exists():
            raise FileExistsError(f"同じ名前のモデルが既にあります: {dst}（別の名前を指定してください）")


MIN_TRAIN_IMAGES = 10  # これより少ないと警告（学習はできるが、良いモデルになりにくい）


def count_set(ts: TrainSettings, sub: str) -> int:
    d = Path(ts.train_dir) / sub
    return len(list(d.glob("*_masks.tif"))) if d.is_dir() else 0


def train_warnings(ts: TrainSettings, gpu_available: bool) -> list[str]:
    """学習を始める前に知らせること（止めはしない）。"""
    w = []
    if not ts.use_gpu or not gpu_available:
        why = "GPU を使わない設定のため" if gpu_available else "GPU が使えないため"
        w.append(f"{why} CPU で学習します。非常に時間がかかります（GPU の数十倍になることがあります）")
    n_train, n_test = count_set(ts, "train"), count_set(ts, "test")
    if n_train < MIN_TRAIN_IMAGES:
        w.append(f"学習用の画像が {n_train} 枚です（目安 {MIN_TRAIN_IMAGES} 枚以上）。少ないと良いモデルになりにくいです")
    if n_test == 0:
        w.append("テスト用の画像が 0 枚です。学習に使っていない画像で改善を確かめられません"
                 "（学習用に整理するときにテストの割合を 0 より大きくしてください。"
                 "評価用の画像を別に用意している場合は、このまま進めて④でそのフォルダを選びます）")
    return w


def run_training(ts: TrainSettings, log: Log = print, runner: Callable | None = None,
                 models_dir: Path | None = None, gpu_available: bool | None = None,
                 should_stop: Callable[[], bool] = lambda: False) -> Path:
    """Cellpose の学習を子プロセスで実行し、できたモデルのパスを返す。

    ts.install なら ~/.cellpose/models/<名前> にもコピーし、そのパスを返す。
    runner(cmd, log, should_stop) -> 終了コード（テスト用に差し替えられる）。
    """
    from .segmenter import cellpose_models_dir, detect_device, resolve_model

    check_train_settings(ts, models_dir)
    if gpu_available is None:
        gpu_available = detect_device()[0] != "cpu"
    for msg in train_warnings(ts, gpu_available):
        log(f"注意: {msg}")
    base = resolve_model(ts.base_model) if ts.base_model else ""
    cmd = train_command(ts, base)
    root = Path(ts.train_dir)
    record = {"app": "CellCounter", "app_version": __version__,
              "started": datetime.now().isoformat(timespec="seconds"),
              "train_settings": ts.to_dict(), "base_model_resolved": base, "command": cmd}
    record_path = root / f"train_{ts.model_name}.json"
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    log("学習コマンド: " + subprocess.list2cmdline(cmd))
    code = (runner or _run_streaming)(cmd, log, should_stop)
    record.update(finished=datetime.now().isoformat(timespec="seconds"), returncode=code)
    model = trained_model_path(ts)
    if should_stop():
        record["status"] = "cancelled"
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError("学習を停止しました")
    if code != 0 or not model.is_file():
        record["status"] = "failed"
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError(f"学習に失敗しました（終了コード {code}）。上のログを確認してください")
    record.update(status="completed", model=str(model))
    if ts.install:
        dst = (models_dir or cellpose_models_dir()) / ts.model_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, dst)
        record["installed"] = str(dst)
        log(f"モデルを {dst} にコピーしました（モデル欄に「{ts.model_name}」と書くだけで使えます）")
        model = dst
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return model


def _run_streaming(cmd: list[str], log: Log, should_stop: Callable[[], bool] = lambda: False) -> int:
    """子プロセスを実行して出力をログに流す。should_stop() が真になったら子プロセスごと止める。"""
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW  # GUI から実行したときに黒い窓を出さない
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)

    def pump():
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log(line)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while proc.poll() is None:
        if should_stop():
            kill_tree(proc.pid)
            break
        time.sleep(0.3)
    code = proc.wait()
    t.join(5)
    return code


def kill_tree(pid: int) -> None:
    """プロセスとその子プロセスを終了する（Windows では taskkill /T）。"""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        import os
        import signal

        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


# ---------------------------------------------------------------- 5. 評価（個数だけ）
EVAL_HEADER = ["Model", "FileName", "TrueCount", "PredCount", "Diff", "Diff_pct"]
EVAL_SUMMARY_HEADER = ["Model", "Images", "TrueTotal", "PredTotal", "Diff", "Diff_pct",
                       "MeanAbsDiff_pct", "RMSE", "RMSPE_pct", "MeanPE_pct", "SDPE_pct",
                       "Slope0", "R2_0", "PE_Images", "Seconds"]
EVAL_DIR = "evaluation"


def truth_for(img: Path) -> Path | None:
    """画像の正解：<名前>_masks.tif、または Cellpose で保存した（目印のない）<名前>_seg.npy。"""
    m = img.with_name(f"{img.stem}_masks.tif")
    if m.is_file():
        return m
    seg = img.with_name(f"{img.stem}_seg.npy")
    if seg.is_file() and not is_prefill(seg):
        return seg
    return None


def load_truth(path: Path) -> np.ndarray:
    if path.name.endswith("_seg.npy"):
        return np.asarray(load_seg(path)["masks"]).squeeze()
    return np.asarray(tifffile.imread(str(path))).squeeze()


def eval_pairs(test_dir: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """(画像, 正解) の組と、正解がない（または下書きのまま）ため対象外にした画像名。"""
    pairs, skipped = [], []
    for img in list_images(test_dir):
        t = truth_for(img)
        if t is None:
            skipped.append(img.name)
        else:
            pairs.append((img, t))
    return pairs, skipped


# 正解の個数ファイル（CSV）：画像に輪郭がなく、画像ごとの細胞の個数だけがある場合
TRUTH_NAME_COLS = ("filename", "file_name", "file", "image", "image_name", "imagename", "name",
                   "画像", "画像名", "ファイル", "ファイル名")
TRUTH_COUNT_COLS = ("count", "truecount", "true_count", "n", "cells", "cell_count", "cellcount",
                    "個数", "細胞数", "正解", "正解の個数", "カウント")


class TruthCsvError(ValueError):
    """正解の個数ファイルの中身の誤り（行番号や名前を添えて知らせる）。"""


def _norm_header(s: str) -> str:
    return str(s).strip().lstrip("\ufeff").lower().replace(" ", "")


def _num(text: str) -> float | None:
    try:
        v = float(str(text).strip().replace(",", ""))
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def read_truth_counts(path: str | Path, log: Log = print) -> list[tuple[str, int | float, int]]:
    """正解の個数ファイル（CSV）を読む。戻り値: [(画像の名前, 個数, 行番号), ...]

    - 1 行目は見出し。画像の名前の列と個数の列を、見出しの名前（file / filename / image / 画像 / ファイル名、
      count / n / 個数 / 細胞数 / 正解 など）で探す。見つからなければ 1 列目 = 名前、2 列目 = 個数
    - 1 行目の 2 列目が数字なら、見出しはないものとして 1 行目から読む
    - 文字コードは UTF-8（BOM あり・なし）、だめなら Shift_JIS（Excel の日本語の CSV）。区切りはカンマかタブ
    - 個数が数字でない・負の値なら、行番号を付けて TruthCsvError。整数でない個数は使うが、知らせる
    """
    path = Path(path)
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise TruthCsvError(f"文字コードが読めません（UTF-8 か Shift_JIS で保存してください）: {path}")
    lines = text.splitlines()
    sample = "\n".join(lines[:5])
    delim = "\t" if sample.count("\t") > sample.count(",") else ","
    rows = [(i, r) for i, r in enumerate(csv.reader(lines, delimiter=delim), start=1)
            if any(c.strip() for c in r)]
    if not rows:
        raise TruthCsvError(f"正解の個数ファイルが空です: {path}")
    first = rows[0][1]
    name_col, count_col, start = 0, 1, 1
    if len(first) >= 2 and _num(first[1]) is not None:
        start = 0  # 見出しなし
    else:
        heads = [_norm_header(c) for c in first]
        name_col = next((i for i, h in enumerate(heads) if h in TRUTH_NAME_COLS), 0)
        count_col = next((i for i, h in enumerate(heads) if h in TRUTH_COUNT_COLS and i != name_col),
                         1 if name_col != 1 else 0)
    out, not_int = [], []
    for line_no, r in rows[start:]:
        name = r[name_col].strip() if len(r) > name_col else ""
        val = r[count_col].strip() if len(r) > count_col else ""
        if not name:
            raise TruthCsvError(f"{line_no} 行目: 画像の名前が空です")
        v = _num(val)
        if v is None:
            raise TruthCsvError(f"{line_no} 行目（{name}）: 個数「{val}」が数字ではありません")
        if v < 0:
            raise TruthCsvError(f"{line_no} 行目（{name}）: 個数が負の値です（{val}）")
        if v.is_integer():
            v = int(v)
        else:
            not_int.append(name)
        out.append((name, v, line_no))
    if not out:
        raise TruthCsvError(f"正解の個数ファイルに、画像の行がありません: {path}")
    if not_int:
        log(f"注意: 個数が整数でない行が {len(not_int)} 行あります（そのまま使います）: "
            + ", ".join(not_int[:5]) + (" ほか" if len(not_int) > 5 else ""))
    return out


def match_truth_counts(images: Sequence[Path], entries: Sequence[tuple[str, int | float, int]]
                       ) -> tuple[list[tuple[Path, int | float]], list[str], list[str]]:
    """画像と個数ファイルの行を、ファイル名で結びつける（大文字小文字は区別しない。拡張子はあってもなくてもよい。
    フォルダ名が付いていれば外す）。戻り値: ([(画像, 個数)], 行のない画像の名前, 画像のない行の名前)。
    同じ画像に当たる行が 2 つ以上あれば TruthCsvError。"""
    keys = []  # (stem, ext or None, 元の名前, 個数, 行番号)
    for name, v, line_no in entries:
        base = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        p = Path(base)
        if p.suffix in IMAGE_EXTS:
            keys.append((p.stem, p.suffix, name, v, line_no))
        else:
            keys.append((base, None, name, v, line_no))
    seen: dict[tuple, str] = {}
    dups = []
    for stem, ext, name, _, line_no in keys:
        k = (stem, ext)
        if k in seen:
            dups.append(f"{seen[k]} と {line_no} 行目の {name}")
        else:
            seen[k] = f"{line_no} 行目の {name}"
    if dups:
        raise TruthCsvError("同じ画像の行が 2 つ以上あります: " + "、".join(dups))
    pairs, missing, used = [], [], set()
    for img in images:
        hits = [k for k in keys if k[0] == img.stem.lower() and k[1] in (None, img.suffix.lower())]
        if len(hits) > 1:
            raise TruthCsvError(f"{img.name} に当たる行が 2 つ以上あります: "
                                + "、".join(f"{h[4]} 行目の {h[2]}" for h in hits))
        if not hits:
            missing.append(img.name)
            continue
        h = hits[0]
        if id(h) in used:  # 拡張子のない行が、拡張子だけ違う 2 枚の画像に当たる
            raise TruthCsvError(f"{h[4]} 行目の {h[2]} に当たる画像が 2 枚以上あります（拡張子まで書いてください）")
        used.add(id(h))
        pairs.append((img, h[3]))
    extra = [k[2] for k in keys if id(k) not in used]
    return pairs, missing, extra


def fmt_count(v: int | float, sign: bool = False) -> str:
    """個数の表示（整数はそのまま、整数でない個数は小数 1 桁）。"""
    if isinstance(v, (int, np.integer)):
        return f"{v:+d}" if sign else f"{v:d}"
    return f"{v:+.1f}" if sign else f"{v:.1f}"


def pixel_hash(path: Path) -> str:
    """画像の画素の中身から作る指紋（ファイル名・形式・圧縮が違っても、画素が同じなら同じ値）。"""
    a = np.ascontiguousarray(read_image(path))
    h = hashlib.sha1(f"{a.shape}{a.dtype.str}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def training_image_dirs(test_dir: Path, train_dirs: Sequence[str | Path] = ()) -> list[Path]:
    """学習に使った画像があるフォルダ。

    train_dirs には学習用フォルダ（②で作るフォルダ。中の train/ を見る）か、画像のフォルダそのものを渡す。
    評価するフォルダが「学習用フォルダ\\test」なら、隣の train/ も自動で加える。
    """
    out: list[Path] = []
    cands = [Path(d) for d in train_dirs if d]
    if test_dir.name.lower() == "test":
        cands.append(test_dir.parent)
    for d in cands:
        d = d / "train" if (d / "train").is_dir() else d
        if d.is_dir() and d.resolve() != test_dir.resolve() and d.resolve() not in [o.resolve() for o in out]:
            out.append(d)
    return out


def find_training_overlap(images: Sequence[Path], train_dirs: Sequence[Path]) -> list[tuple[str, str]]:
    """評価用の画像のうち、学習用の画像と画素が同じもの：[(評価用の名前, 学習用の名前), ...]。"""
    known: dict[str, str] = {}
    for d in train_dirs:
        for p in list_images(d):
            try:
                known.setdefault(pixel_hash(p), p.name)
            except Exception:
                pass  # 読めない画像は比べない
    if not known:
        return []
    hits = []
    for p in images:
        try:
            h = pixel_hash(p)
        except Exception:
            continue
        if h in known:
            hits.append((p.name, known[h]))
    return hits


def count_diff(true_n: int, pred_n: int) -> tuple[int, float | str]:
    """(差, 差%)。差 = モデル − 正解。正解が 0 個なら % は空欄。"""
    d = pred_n - true_n
    if not isinstance(d, (int, np.integer)):  # 個数ファイルの個数が整数でないとき
        d = round(float(d), 2)
    return d,(round(d / true_n * 100, 1) if true_n else "")


def count_metrics(true_counts: Sequence[int], pred_counts: Sequence[int]) -> dict:
    """画像ごとの個数から、一致の指標を計算する（y = 正解（手動）、ŷ = モデル（自動））。

    - RMSE（個）     = sqrt(mean((y − ŷ)²))
    - PE             = (ŷ − y) / y（＋ は数え過ぎ、− は数え漏れ。差 = モデル − 正解 と同じ向き）。
                       正解 0 個の画像は PE が出せないので除く（2.3.0 は (y − ŷ) / y で、符号が逆だった）
    - RMSPE（%）     = sqrt(mean(PE²))、平均 PE（%）、PE の SD（%、n で割る）→ RMSPE² = 平均PE² + SD²
    - 傾き（切片 0） = Σ y·ŷ / Σ y²（横軸 正解、縦軸 モデルの原点を通る直線。1 なら比例して一致）
    - R²（切片 0）   = 1 − Σ(ŷ − 傾き·y)² / Σ ŷ²（Excel の近似曲線で切片を 0 にしたときと同じ定義）
    計算できないものは空欄（""）。
    """
    y = np.asarray(true_counts, dtype=float)
    yh = np.asarray(pred_counts, dtype=float)
    out: dict = {"RMSE": "", "RMSPE_pct": "", "MeanPE_pct": "", "SDPE_pct": "",
                 "Slope0": "", "R2_0": "", "PE_Images": 0}
    if y.size == 0:
        return out
    out["RMSE"] = round(float(np.sqrt(np.mean((y - yh) ** 2))), 2)
    ok = y > 0
    out["PE_Images"] = int(ok.sum())
    if ok.any():
        pe = (yh[ok] - y[ok]) / y[ok]
        out["RMSPE_pct"] = round(float(np.sqrt(np.mean(pe ** 2))) * 100, 2)
        out["MeanPE_pct"] = round(float(np.mean(pe)) * 100, 2)
        out["SDPE_pct"] = round(float(np.std(pe)) * 100, 2)  # ddof=0（n で割る）
    sxx = float(np.sum(y * y))
    if sxx > 0:
        slope = float(np.sum(y * yh)) / sxx
        out["Slope0"] = round(slope, 4)
        syy = float(np.sum(yh * yh))
        if syy > 0:
            out["R2_0"] = round(1 - float(np.sum((yh - slope * y) ** 2)) / syy, 4)
    return out


def model_label(model: str) -> str:
    return model or "既定のモデル"  # Cellpose 4.2 以降の既定は cpsam_v2（版によって違う）


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(name).name) or "model"


def evaluate_models(test_dir: str | Path, models: Sequence[str], s: Settings | None = None,
                    segmenter_factory: Callable | None = None, out_dir: str | Path | None = None,
                    log: Log = print, on_row: Callable[[dict], None] | None = None,
                    should_stop: Callable[[], bool] = lambda: False, save_overlay: bool = True,
                    train_dirs: Sequence[str | Path] = (), truth_csv: str | Path | None = None) -> dict:
    """正解付き画像をモデルで数え、正解の個数と比べる（合否の判定はしない）。

    - 正解は <名前>_masks.tif か、Cellpose で保存した <名前>_seg.npy（下書きの目印がないもの）
    - truth_csv（正解の個数ファイル）を渡すと、正解の個数はそのファイルから取る（輪郭のファイルより優先。
      輪郭がなく、画像ごとの個数だけがある場合）。ファイルに行のない画像は対象外
    - 境界細胞除去は行わない（正解も画像全体の細胞を描いているため）
    - 結果は <test_dir>/evaluation/ に evaluation.csv（画像ごと）と evaluation_summary.csv（合計）、
      モデルごとの輪郭の重ね画像 <名前>__<モデル>.png、正解の重ね画像 <名前>__truth.png
    - 学習に使った画像（train_dirs と、test_dir が「学習用フォルダ\\test」なら隣の train/）と画素が同じ画像が
      評価用にあれば、知らせる（止めはしない。学習に使った画像では、実際より良い数字が出るため）
    戻り値: {"summaries": [...], "out_dir": Path, "skipped": [...], "status": "completed" | "cancelled",
            "overlap": [(評価用の名前, 学習用の名前), ...], "overlap_checked": 調べたかどうか,
            "truth_source": "masks" | "csv", "csv_extra": [画像のない行の名前]}
    """
    from .analysis import make_overlay
    from .imagefile import write_png

    test_dir = Path(test_dir)
    extra: list[str] = []
    if truth_csv:
        entries = read_truth_counts(truth_csv, log)
        pairs, skipped, extra = match_truth_counts(list_images(test_dir), entries)
        log(f"正解の個数: {truth_csv} の {len(entries)} 行を使います（輪郭のファイルがあっても、こちらを使います）")
        if extra:
            log(f"注意: 個数ファイルにあるのに、フォルダに画像がない行 {len(extra)} 行: "
                + ", ".join(extra[:10]) + (" ほか" if len(extra) > 10 else ""))
        if not pairs:
            raise FileNotFoundError(
                f"個数ファイルの名前と一致する画像がありません: {test_dir}\n"
                "（個数ファイルの 1 列目に、画像のファイル名を書いてください）")
        if skipped:
            log(f"個数ファイルに行がないため対象外: {len(skipped)} 枚: "
                + ", ".join(skipped[:10]) + (" ほか" if len(skipped) > 10 else ""))
    else:
        pairs, skipped = eval_pairs(test_dir)
        if not pairs:
            raise FileNotFoundError(
                f"正解のある画像がありません: {test_dir}\n"
                "（画像と同じフォルダに、Cellpose で保存した <名前>_seg.npy か <名前>_masks.tif が必要です。"
                "画像ごとの個数だけがあるときは、正解の個数ファイル（CSV）を指定してください）")
        if skipped:
            log(f"正解がない（または下書きのまま）ため対象外: {len(skipped)} 枚")
    tdirs = training_image_dirs(test_dir, train_dirs)
    overlap = find_training_overlap([img for img, _ in pairs], tdirs) if tdirs else []
    if not tdirs:
        log("学習用の画像のフォルダが分からないため、学習に使った画像が混ざっていないかは確かめていません")
    elif overlap:
        log(f"注意: 学習に使った画像が {len(overlap)} 枚含まれています（数字が実際より良く出ます）: "
            + ", ".join(e if e == t else f"{e}（学習用の {t}）" for e, t in overlap))
    else:
        log("学習に使った画像は含まれていません（" + ", ".join(str(d) for d in tdirs) + " と比べました）")
    s = s or Settings()
    if segmenter_factory is None:
        from .segmenter import CellposeSegmenter

        segmenter_factory = lambda st: CellposeSegmenter(st, log)  # noqa: E731
    out = Path(out_dir) if out_dir else test_dir / EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    log(f"評価: 正解のある画像 {len(pairs)} 枚 × モデル {len(models)} 個")

    rows, summaries, status = [], [], "completed"
    truths: dict[Path, int | float] = {}  # 画像ごとの正解の個数
    for model in models:
        if should_stop():
            status = "cancelled"
            break
        label = model_label(model)
        t0 = time.perf_counter()
        seg = segmenter_factory(replace(s, model_path=model))
        log(f"モデル: {label}")
        mrows = []
        for img, truth in pairs:
            if should_stop():
                status = "cancelled"
                break
            image = read_image(img)
            if img not in truths:
                if isinstance(truth, Path):  # 輪郭のファイル
                    mask = load_truth(truth)
                    truths[img] = count_cells(mask)
                    if save_overlay:
                        write_png(out / f"{img.stem}__truth.png", make_overlay(image, relabel_sequential(mask)))
                else:  # 個数ファイルの個数（正解の重ね画像はない）
                    truths[img] = truth
            pred, _ = seg.segment(image)
            pred = relabel_sequential(np.asarray(pred))
            if save_overlay:
                write_png(out / f"{img.stem}__{_safe(label)}.png", make_overlay(image, pred))
            nt, np_ = truths[img], count_cells(pred)
            d, dp = count_diff(nt, np_)
            r = {"Model": label, "FileName": img.name, "TrueCount": nt, "PredCount": np_, "Diff": d, "Diff_pct": dp}
            mrows.append(r)
            log(f"  {img.name}: 正解 {fmt_count(nt)} / モデル {np_}（差 {fmt_count(d, True)}" + (f", {dp:+.1f}%" if dp != "" else "") + "）")
            if on_row:
                on_row(r)
        tt = sum(r["TrueCount"] for r in mrows)
        if isinstance(tt, float):
            tt = round(tt, 2)
        pt = sum(r["PredCount"] for r in mrows)
        d, dp = count_diff(tt, pt)
        abs_pct = [abs(r["Diff_pct"]) for r in mrows if r["Diff_pct"] != ""]
        summaries.append({"Model": label, "Images": len(mrows), "TrueTotal": tt, "PredTotal": pt,
                          "Diff": d, "Diff_pct": dp,
                          "MeanAbsDiff_pct": round(float(np.mean(abs_pct)), 1) if abs_pct else "",
                          **count_metrics([r["TrueCount"] for r in mrows], [r["PredCount"] for r in mrows]),
                          "Seconds": round(time.perf_counter() - t0, 1)})
        rows += mrows
        if status == "cancelled":
            break

    _write_csv(out / "evaluation.csv", EVAL_HEADER, rows)
    _write_csv(out / "evaluation_summary.csv", EVAL_SUMMARY_HEADER, summaries)
    return {"summaries": summaries, "out_dir": out, "skipped": skipped, "status": status,
            "overlap": overlap, "overlap_checked": bool(tdirs),
            "truth_source": "csv" if truth_csv else "masks", "csv_extra": extra}


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 手順書
HOWTO = """\
Cellpose 再学習用の書き出し（CellCounter）

このフォルダには、画像と、今のモデルの結果を「下書き」として入れた <名前>_seg.npy が入っています。

1. CellCounter の「学習」タブ①の「2. Cellpose で開いて直す」を押す（最初の下書きが開く）。
   または、Cellpose を起動して（python -m cellpose）、このフォルダの画像をドラッグ＆ドロップして開く。
2. 下書きのマスクが表示される。
   ← → キーで同じフォルダの前後の画像へ移れる（移る前に Ctrl + S で保存する。自動では保存されない）。
3. マスクを直す
   - 消す：消したいマスクの上で Ctrl + クリック
   - 足す：右クリックで描き始め、細胞の輪郭をなぞって始点に戻る（もう一度右クリックでも閉じる）
   - 1 つの細胞が 2 つに分かれている：片方を消してから、細胞全体をなぞり直す
   - 2 つの細胞が 1 つになっている：消してから、1 つずつなぞり直す
   - 細胞でないもの（ゴミ・気泡など）や、数えない対象（決めた基準に従う）にマスクが付いていたら消す
4. Ctrl + S で保存する（<名前>_seg.npy が上書きされる）。
   直す所がなくても、確認した画像は必ず保存する。保存した画像だけが学習に使われる。
5. CellCounter の「学習」タブで、② 学習用に整理 → ③ 学習 → ④ 評価 と進める。
   （コマンドで行う場合:
       cellcounter collect-train <このフォルダ> --out <学習用フォルダ>
       cellcounter train <学習用フォルダ> --name <モデル名>
       cellcounter evaluate <学習用フォルダ>\\test --model <モデル名> --compare cpsam_v2 ）

コツ
- 数える・数えない の基準（浮遊細胞、死細胞、重なった細胞など）を先に決め、全員で同じ基準で直す。
- 画像の端で切れている細胞も、見えている部分をなぞる（CellCounter の境界除去は解析時に行う）。
"""


def write_howto(out: Path) -> None:
    (Path(out) / HOWTO_FILE).write_text(HOWTO, encoding="utf-8")
