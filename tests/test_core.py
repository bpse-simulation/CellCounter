"""Cellpose なしで動くテスト（スタブ分割器を使用）。

    python -m pytest tests          # pytest がある場合
    python tests/test_core.py       # pytest がなくても実行可
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # 画面を出さずに Qt を使う（Cellpose の GUI のテスト）
try:  # Windows では torch より先に Qt の DLL を読み込まないと、後で QtWidgets が読めなくなる
    import PySide6.QtWidgets  # noqa: F401
except Exception:
    pass

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellcounter.analysis import (  # noqa: E402
    count_cells, edge_labels, make_overlay, measure_cells, outlines, relabel_sequential, split_edge_cells,
)
from cellcounter.config import Settings  # noqa: E402
from cellcounter.imagefile import list_images, read_image, write_png  # noqa: E402
from cellcounter.pipeline import run_batch  # noqa: E402


def synthetic_image(h=200, w=240, centers=((10, 50), (100, 120), (150, 60), (100, 235))):
    yy, xx = np.indices((h, w))
    img = np.full((h, w), 100, np.uint16)
    for cy, cx in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= 12 ** 2] = 3000
    return img


class StubSegmenter:
    device = "stub"
    model_name = "threshold+label"

    def segment(self, image):
        g = image if image.ndim == 2 else image.mean(-1)
        masks, _ = ndi.label(g > g.mean() * 1.5)
        return masks.astype(np.int32), None


# ---------------------------------------------------------------- analysis
def test_edge_labels_directions():
    m = np.zeros((10, 10), int)
    m[0:2, 4:6] = 1   # top
    m[8:10, 4:6] = 2  # bottom
    m[4:6, 0:2] = 3   # left
    m[4:6, 8:10] = 4  # right
    m[4:6, 4:6] = 5   # center
    assert set(edge_labels(m, ["top"], 2)) == {1}
    assert set(edge_labels(m, ["top", "left"], 2)) == {1, 3}
    assert set(edge_labels(m, ["top", "bottom", "left", "right"], 2)) == {1, 2, 3, 4}
    assert edge_labels(m, [], 2).size == 0


def test_margin():
    m = np.zeros((20, 20), int)
    m[3:6, 8:12] = 1  # 端から 3px 離れている
    assert edge_labels(m, ["top"], 2).size == 0
    assert set(edge_labels(m, ["top"], 4)) == {1}


def test_split_and_relabel():
    m = np.zeros((10, 10), int)
    m[0:2, 0:2] = 3
    m[5:7, 5:7] = 7
    kept, removed, ids = split_edge_cells(m, ["top"], 1)
    assert list(ids) == [3]
    assert count_cells(kept) == 1 and count_cells(removed) == 1
    r = relabel_sequential(kept)
    assert r.max() == 1 and (r > 0).sum() == 4


def test_measure():
    m = np.zeros((10, 10), int)
    m[2:4, 2:6] = 1  # 8px, 重心 (2.5, 3.5)
    inten = np.zeros((10, 10))
    inten[2:4, 2:6] = 10
    t = measure_cells(m, inten, np.array([1]))
    assert list(t.area_px) == [8]
    assert abs(t.centroid_y[0] - 2.5) < 1e-9 and abs(t.centroid_x[0] - 3.5) < 1e-9
    assert t.mean_intensity[0] == 10 and t.edge_removed[0]


def test_outlines_and_overlay_colors():
    m = np.zeros((9, 9), int)
    m[2:7, 2:7] = 1
    o = outlines(m)
    assert o[2, 2] and o[2, 4] and not o[4, 4] and not o[0, 0]
    rm = np.zeros_like(m)
    rm[0:2, 0:2] = 2
    ov = make_overlay(np.random.rand(9, 9), m, rm)
    assert tuple(ov[2, 4]) == (0, 255, 0)   # 採用 = 緑
    assert tuple(ov[0, 0]) == (255, 0, 0)   # 除去 = 赤（旧版の BGR 取り違え対策）


# ---------------------------------------------------------------- I/O
def test_unicode_paths_and_rgba():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "日本語フォルダ"
        folder.mkdir()
        rgba = np.zeros((20, 30, 4), np.uint8)
        rgba[..., 0] = 200  # R
        rgba[..., 3] = 255
        p = folder / "画像1.png"
        import cv2
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        buf.tofile(str(p))
        img = read_image(p)
        assert img.shape == (20, 30, 3) and img[0, 0, 0] == 200 and img[0, 0, 2] == 0
        write_png(folder / "x_overlay.png", img)
        write_png(folder / "画像1_flows.png", img)  # Cellpose の学習が作るファイル
        assert [f.name for f in list_images(folder)] == ["画像1.png"]  # 出力ファイルは除外


# ---------------------------------------------------------------- pipeline
def test_pipeline_end_to_end():
    import tifffile

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "入力 画像"
        src.mkdir()
        tifffile.imwrite(str(src / "a.tif"), synthetic_image())
        tifffile.imwrite(str(src / "b.tif"), synthetic_image(centers=((100, 100),)))
        (src / "broken.png").write_bytes(b"not an image")

        s = Settings(input_dir=str(src), edges=["top", "right"], edge_margin=2,
                     save_masks=True, pixel_size_um=0.5)
        events = []
        summary = run_batch(s, lambda k, **kw: events.append((k, kw)),
                            segmenter_factory=lambda st: StubSegmenter())

        out = src / "results"
        assert summary["processed"] == 3 and summary["errors"] == 1
        rows = list(csv.DictReader(open(out / "image_summary.csv", encoding="utf-8-sig")))
        by = {r["FileName"]: r for r in rows}
        # a.tif: 4 個中、上端 (10,50) と右端 (100,235) が除去 → 2 個
        assert by["a.tif"]["CellCount"] == "4" and by["a.tif"]["FilteredCellCount"] == "2"
        assert by["a.tif"]["EdgeRemovedCount"] == "2"
        assert by["b.tif"]["FilteredCellCount"] == "1"
        assert by["broken.png"]["Error"]
        cells = list(csv.DictReader(open(out / "cell_measurements.csv", encoding="utf-8-sig")))
        assert len(cells) == 5 and float(cells[0]["Area_um2"]) > 0
        assert (out / "a_overlay.png").exists() and (out / "a_cp_masks.png").exists()
        rec = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        assert rec["status"] == "completed" and rec["settings"]["edges"] == ["top", "right"]
        assert Settings.load(out / "settings.json").edges == ["top", "right"]  # 再実行用に読める
        kinds = [k for k, _ in events]
        assert kinds[0] == "start" and kinds[-1] == "finished"


def test_pipeline_stop():
    import tifffile

    with tempfile.TemporaryDirectory() as d:
        src = Path(d)
        for i in range(5):
            tifffile.imwrite(str(src / f"{i}.tif"), synthetic_image())
        n = {"r": 0}

        def emit(k, **kw):
            if k == "result":
                n["r"] += 1

        summary = run_batch(Settings(input_dir=str(src)), emit, should_stop=lambda: n["r"] >= 2,
                            segmenter_factory=lambda st: StubSegmenter())
        assert summary["status"] == "cancelled" and summary["processed"] == 2
        rows = list(csv.DictReader(open(src / "results" / "image_summary.csv", encoding="utf-8-sig")))
        assert len(rows) == 2


def _run_seg(fake_cellpose: bool):
    """ピリオドを含むファイル名で _seg.npy の名前が正しいか確認する。"""
    import os
    import types

    import tifffile

    saved = {k: sys.modules.get(k) for k in ("cellpose", "cellpose.io")}
    if fake_cellpose:
        # Cellpose 本体と同じく os.path.splitext で拡張子を落として _seg.npy を付ける
        cp = types.ModuleType("cellpose")
        cpio = types.ModuleType("cellpose.io")

        def masks_flows_to_seg(images, masks, flows, file_names, **kw):
            base = os.path.splitext(file_names)[0]
            np.save(base + "_seg.npy", {"masks": masks, "filename": file_names}, allow_pickle=True)

        cpio.masks_flows_to_seg = masks_flows_to_seg
        cp.io = cpio
        sys.modules["cellpose"], sys.modules["cellpose.io"] = cp, cpio
    else:
        sys.modules["cellpose"] = None  # import 失敗 → 簡易形式で保存する経路
    try:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            names = ["0.1_test.tif", "a.b.c.tif", "plain.tif"]
            for n in names:
                tifffile.imwrite(str(src / n), synthetic_image())
            run_batch(Settings(input_dir=str(src), save_seg=True), lambda k, **kw: None,
                      segmenter_factory=lambda st: StubSegmenter())
            out = src / "results"
            got = sorted(p.name for p in out.glob("*_seg.npy"))
            assert got == ["0.1_test_seg.npy", "a.b.c_seg.npy", "plain_seg.npy"], got
            dat = np.load(str(out / "0.1_test_seg.npy"), allow_pickle=True).item()
            assert dat["filename"] == str(src / "0.1_test.tif")
            assert dat["masks"].max() == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_seg_npy_name_with_period_cellpose():
    _run_seg(fake_cellpose=True)


def test_seg_npy_name_with_period_fallback():
    _run_seg(fake_cellpose=False)


# ---------------------------------------------------------------- Cellpose への引数
CELLPOSE4_EVAL_ARGS = {  # cellpose 4 の CellposeModel.eval の引数名（一部）
    "x", "batch_size", "normalize", "diameter", "flow_threshold", "cellprob_threshold",
    "min_size", "niter", "augment", "tile_overlap",
}


def test_eval_kwargs_defaults():
    from cellcounter.segmenter import build_eval_kwargs

    kw = build_eval_kwargs(Settings(), CELLPOSE4_EVAL_ARGS)
    assert kw["diameter"] is None and kw["niter"] is None  # 0 = 自動 → None
    assert kw["normalize"] == {"percentile": [1.0, 99.0]}
    assert kw["flow_threshold"] == 0.4 and kw["cellprob_threshold"] == 0.0 and kw["min_size"] == 15


def test_eval_kwargs_custom_and_filtered():
    from cellcounter.segmenter import build_eval_kwargs

    s = Settings(diameter=40, norm_percentile_low=3, norm_percentile_high=98, niter=2000)
    kw = build_eval_kwargs(s, CELLPOSE4_EVAL_ARGS)
    assert kw["diameter"] == 40 and kw["niter"] == 2000
    assert kw["normalize"] == {"percentile": [3.0, 98.0]}
    # eval が受け取らない引数は渡さない
    assert "niter" not in build_eval_kwargs(s, {"x", "diameter"})


def test_settings_validation():
    s = Settings.from_dict({"norm_percentile_low": 99, "norm_percentile_high": 1, "niter": -5})
    assert (s.norm_percentile_low, s.norm_percentile_high, s.niter) == (1.0, 99.0, 0)
    # 以前の settings.json（新しい項目がない）も読める
    s = Settings.from_dict({"diameter": 30})
    assert s.diameter == 30 and s.niter == 0 and s.norm_percentile_high == 99.0


def test_cli_options():
    from cellcounter.cli import _build_parser, _settings_from_args

    a = _build_parser().parse_args(["run", "in", "--norm-percentile", "2", "98", "--niter", "1500"])
    s = _settings_from_args(a)
    assert (s.norm_percentile_low, s.norm_percentile_high, s.niter) == (2.0, 98.0, 1500)


# ---------------------------------------------------------------- 再学習
def _no_cellpose():
    """cellpose を import できない状態にする（実環境に cellpose があっても同じ結果になるように）。"""
    saved = sys.modules.get("cellpose")
    sys.modules["cellpose"] = None
    return saved


def _restore_cellpose(saved):
    if saved is None:
        sys.modules.pop("cellpose", None)
    else:
        sys.modules["cellpose"] = saved


def test_export_train_writes_prefill_and_protects_confirmed():
    import tifffile

    from cellcounter.training import HOWTO_FILE, INFO_FILE, PREFILL_KEY, export_training, is_prefill

    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "画像", Path(d) / "書き出し"
        src.mkdir()
        for i in range(3):
            tifffile.imwrite(str(src / f"img{i}.tif"), synthetic_image())
        res = export_training(Settings(input_dir=str(src)), out,
                              segmenter_factory=lambda st: StubSegmenter(), log=lambda m: None)
        assert res["written"] == ["img0.tif", "img1.tif", "img2.tif"]  # フォルダの画像をすべて
        assert (out / HOWTO_FILE).exists() and (out / INFO_FILE).exists()
        seg = out / "img0_seg.npy"
        dat = np.load(str(seg), allow_pickle=True).item()
        assert dat[PREFILL_KEY] and dat["masks"].max() == 4 and dat["masks"].dtype == np.uint16
        assert dat["filename"] == str((out / "img0.tif").resolve()) and (out / "img0.tif").exists()
        assert dat["outlines"].max() == 4 and dat["outlines"].sum() < dat["masks"].sum()
        assert is_prefill(seg)

        # Cellpose の GUI で保存した（目印が消えた）ことにする → もう一度書き出しても上書きしない
        dat.pop(PREFILL_KEY)
        dat["masks"][:] = 0
        np.save(str(seg), dat, allow_pickle=True)
        assert not is_prefill(seg)
        from cellcounter.training import first_unconfirmed

        assert first_unconfirmed(out).name == "img1.tif"  # 確認済みの img0 を飛ばして続きから開く
        res = export_training(Settings(input_dir=str(src)), out,
                              segmenter_factory=lambda st: StubSegmenter(), log=lambda m: None)
        assert res["kept"] == ["img0.tif"] and "img0.tif" not in res["written"]
        assert np.load(str(seg), allow_pickle=True).item()["masks"].max() == 0


def test_assign_sets_deterministic():
    from cellcounter.training import assign_sets

    names = [f"img{i:02d}" for i in range(30)]
    a = assign_sets(names, 0.2)
    assert a == assign_sets(list(reversed(names)), 0.2)  # 順番によらず同じ
    n_test = sum(v == "test" for v in a.values())
    assert 1 <= n_test < 30
    assert set(assign_sets(["x", "y"], 0.2).values()) == {"train", "test"}  # 2 枚なら 1 枚ずつ
    assert assign_sets(["x"], 0.5) == {"x": "train"}                          # 1 枚なら train
    assert set(assign_sets(names, 0).values()) == {"train"}                    # 0 なら全部 train


def test_collect_train_uses_only_saved():
    import tifffile

    from cellcounter.training import PREFILL_KEY, TRAIN_SET_FILE, collect_training, write_seg_npy

    with tempfile.TemporaryDirectory() as d:
        exp, out = Path(d) / "exp", Path(d) / "train set"
        exp.mkdir()
        masks = np.zeros((20, 20), np.int32)
        masks[2:6, 2:6] = 7      # ラベル番号が飛んでいても 1.. に振り直す
        masks[10:15, 10:15] = 9
        for i in range(6):
            tifffile.imwrite(str(exp / f"s{i}.tif"), np.zeros((20, 20), np.uint16))
            write_seg_npy(exp / f"s{i}_seg.npy", masks, exp / f"s{i}.tif")
        for i in range(4):  # 4 枚だけ「GUI で保存」
            p = exp / f"s{i}_seg.npy"
            dat = np.load(str(p), allow_pickle=True).item()
            dat.pop(PREFILL_KEY)
            np.save(str(p), dat, allow_pickle=True)
        np.save(str(exp / "orphan_seg.npy"), {"masks": masks}, allow_pickle=True)  # 画像がない

        res = collect_training([exp], out, test_fraction=0.25, log=lambda m: None)
        assert res["n_train"] + res["n_test"] == 4 and res["n_test"] >= 1
        assert res["n_prefill"] == 2 and res["missing_image"] == ["orphan_seg.npy"]
        files = sorted(p.name for p in (out / "train").glob("*")) + sorted(p.name for p in (out / "test").glob("*"))
        assert len(files) == 8 and all(not f.startswith(("s4", "s5")) for f in files)
        m = tifffile.imread(str(next((out / "train").glob("*_masks.tif"))))
        assert m.dtype == np.uint16 and set(np.unique(m)) == {0, 1, 2}
        assert (out / TRAIN_SET_FILE).exists()

        # もう一度実行しても同じ振り分け
        before = {p.name for p in (out / "test").glob("*")}
        collect_training([exp], out, test_fraction=0.25, log=lambda m: None)
        assert {p.name for p in (out / "test").glob("*")} == before


def test_collect_train_without_saved_images_fails():
    import tifffile

    from cellcounter.training import collect_training, write_seg_npy

    with tempfile.TemporaryDirectory() as d:
        exp = Path(d)
        tifffile.imwrite(str(exp / "a.tif"), np.zeros((8, 8), np.uint16))
        write_seg_npy(exp / "a_seg.npy", np.ones((8, 8), int), exp / "a.tif")
        try:
            collect_training([exp], exp / "out", log=lambda m: None)
        except ValueError as e:
            assert "下書きのまま 1 枚" in str(e)
        else:
            raise AssertionError("下書きだけなら失敗するはず")


def test_train_command_and_checks():
    import tifffile

    from cellcounter.config import TrainSettings
    from cellcounter.training import check_train_settings, run_training, train_command

    with tempfile.TemporaryDirectory() as d:
        root, models = Path(d) / "set", Path(d) / "models"
        (root / "train").mkdir(parents=True)
        (root / "test").mkdir()
        models.mkdir()
        tifffile.imwrite(str(root / "train" / "a_masks.tif"), np.ones((4, 4), np.uint16))
        ts = TrainSettings(train_dir=str(root), model_name="mymodel", n_epochs=3)
        cmd = train_command(ts, "cpsam", python="python")
        assert cmd[:4] == ["python", "-m", "cellpose", "--train"] and "--use_gpu" in cmd
        assert "--test_dir" not in cmd  # test に正解がなければ付けない
        assert cmd[cmd.index("--n_epochs") + 1] == "3" and cmd[cmd.index("--model_name_out") + 1] == "mymodel"
        assert cmd[cmd.index("--pretrained_model") + 1] == "cpsam" and cmd[cmd.index("--mask_filter") + 1] == "_masks"
        tifffile.imwrite(str(root / "test" / "b_masks.tif"), np.ones((4, 4), np.uint16))
        ts.use_gpu = False
        cmd = train_command(ts, "cpsam")
        assert "--test_dir" in cmd and "--use_gpu" not in cmd

        for bad in ("", "my model", "a/b"):
            try:
                check_train_settings(TrainSettings(train_dir=str(root), model_name=bad), models)
            except ValueError:
                pass
            else:
                raise AssertionError(bad)
        (models / "exists").write_bytes(b"x")  # 同名のモデルは上書きしない
        try:
            check_train_settings(TrainSettings(train_dir=str(root), model_name="exists"), models)
        except FileExistsError:
            pass
        else:
            raise AssertionError("同名モデル")

        # 学習（子プロセス）をスタブにして、できたモデルのコピーまで
        def fake_runner(cmd, log, should_stop):
            out = root / "train" / "models"
            out.mkdir(exist_ok=True)
            (out / cmd[cmd.index("--model_name_out") + 1]).write_bytes(b"weights")
            return 0

        logs = []
        model = run_training(ts, log=logs.append, runner=fake_runner, models_dir=models, gpu_available=True)
        assert model == models / "mymodel" and model.read_bytes() == b"weights"
        assert json.loads((root / "train_mymodel.json").read_text(encoding="utf-8"))["status"] == "completed"
        assert any("CPU で学習" in m for m in logs)  # ts.use_gpu = False にしたので警告が出る


def test_train_warnings():
    import tifffile

    from cellcounter.config import TrainSettings
    from cellcounter.training import train_warnings

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "train").mkdir()
        (root / "test").mkdir()
        ts = TrainSettings(train_dir=str(root), model_name="m")
        for i in range(3):
            tifffile.imwrite(str(root / "train" / f"a{i}_masks.tif"), np.ones((4, 4), np.uint16))
        w = train_warnings(ts, gpu_available=False)
        assert len(w) == 3  # GPU なし・10 枚未満・テスト 0 枚
        assert "GPU が使えない" in w[0] and "3 枚" in w[1] and "テスト用の画像が 0 枚" in w[2]
        for i in range(3, 12):
            tifffile.imwrite(str(root / "train" / f"a{i}_masks.tif"), np.ones((4, 4), np.uint16))
        tifffile.imwrite(str(root / "test" / "b_masks.tif"), np.ones((4, 4), np.uint16))
        assert train_warnings(ts, gpu_available=True) == []
        ts.use_gpu = False
        assert "GPU を使わない設定" in train_warnings(ts, gpu_available=True)[0]


def _eval_folder(d: Path) -> Path:
    """正解付きフォルダ：a は _masks.tif、b は Cellpose で保存した _seg.npy、c は下書き（対象外）、e は正解なし。"""
    import tifffile

    from cellcounter.training import PREFILL_KEY

    test = d / "正解付き"
    test.mkdir()
    for name, centers in (("a", ((100, 120), (150, 60))), ("b", ((60, 60),)), ("c", ((60, 60),)),
                          ("e", ((60, 60),))):
        img = synthetic_image(centers=centers)
        tifffile.imwrite(str(test / f"{name}.tif"), img)
        truth, _ = ndi.label(img > img.mean() * 1.5)
        if name == "a":
            tifffile.imwrite(str(test / "a_masks.tif"), truth.astype(np.uint16))
        elif name == "b":
            np.save(str(test / "b_seg.npy"), {"masks": truth.astype(np.uint16)}, allow_pickle=True)
        elif name == "c":
            np.save(str(test / "c_seg.npy"), {"masks": truth.astype(np.uint16), PREFILL_KEY: True}, allow_pickle=True)
    return test


def test_save_seg_keeps_confirmed_outlines():
    """解析で _seg.npy を保存しても、人が確認した輪郭（目印のない _seg.npy）は上書きしない。"""
    from cellcounter.pipeline import _save_seg
    from cellcounter.training import PREFILL_KEY

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        img = np.zeros((20, 20), np.uint8)
        masks = np.zeros((20, 20), np.uint16)
        masks[2:5, 2:5] = 1
        truth = np.zeros((20, 20), np.uint16)
        truth[10:15, 10:15] = 7
        np.save(str(d / "a_seg.npy"), {"masks": truth}, allow_pickle=True)                   # 確認済み
        np.save(str(d / "b_seg.npy"), {"masks": truth, PREFILL_KEY: True}, allow_pickle=True)  # 下書き
        logs = []
        for name in ("a", "b"):
            _save_seg(d, d / f"{name}.tif", img, masks, None, logs.append)
        a = np.load(str(d / "a_seg.npy"), allow_pickle=True).item()
        b = np.load(str(d / "b_seg.npy"), allow_pickle=True).item()
        assert PREFILL_KEY not in a and np.array_equal(a["masks"], truth)  # そのまま
        assert b[PREFILL_KEY] and np.array_equal(np.asarray(b["masks"]), masks)  # 下書きは新しい結果に
        assert any("上書きしません" in m for m in logs)


def test_read_truth_counts_formats():
    from cellcounter.training import TruthCsvError, read_truth_counts

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def read(text, enc="utf-8", name="t.csv"):
            p = d / name
            p.write_bytes(text.encode(enc))
            logs = []
            return read_truth_counts(p, logs.append), logs

        rows, _ = read("FileName,Count\na.tif,12\nb.tif,3\n")
        assert [(n, v) for n, v, _ in rows] == [("a.tif", 12), ("b.tif", 3)] and isinstance(rows[0][1], int)
        rows, _ = read("個数,ファイル名\n12,a.tif\n", enc="cp932")        # Excel の日本語の CSV、列の順が逆
        assert [(n, v) for n, v, _ in rows] == [("a.tif", 12)]
        rows, _ = read("\ufeff画像\t細胞数\na\t7\n")                          # BOM 付き、タブ区切り
        assert [(n, v) for n, v, _ in rows] == [("a", 7)]
        rows, _ = read("a.tif,5\nb.tif,6\n")                                 # 見出しなし
        assert [n for n, _, _ in rows] == ["a.tif", "b.tif"]
        rows, _ = read("sample,manual,memo\na.tif,4,x\n")                     # 見出しが分からない → 1・2 列目
        assert rows[0][:2] == ("a.tif", 4)
        rows, logs = read("file,count\na.tif,12.5\nb.tif,3.0\n")             # 整数でない個数は使うが知らせる
        assert rows[0][1] == 12.5 and rows[1][1] == 3 and any("整数でない" in m for m in logs)
        for bad, word in (("file,count\na.tif,12\nb.tif,abc\n", "3 行目"),
                          ("file,count\na.tif,-1\n", "負"),
                          ("file,count\n,4\n", "名前が空"),
                          ("file,count\n", "画像の行がありません")):
            with pytest.raises(TruthCsvError, match=word):
                read(bad)


def test_match_truth_counts():
    from cellcounter.training import TruthCsvError, match_truth_counts

    imgs = [Path("x/A.tif"), Path("x/b.png"), Path("x/c.tif")]
    pairs, missing, extra = match_truth_counts(imgs, [("a.TIF", 5, 2), (r"D:\other\b", 6, 3), ("zzz.tif", 1, 4)])
    assert [(p.name, v) for p, v in pairs] == [("A.tif", 5), ("b.png", 6)]   # 大文字小文字・拡張子なし・フォルダ名
    assert missing == ["c.tif"] and extra == ["zzz.tif"]
    with pytest.raises(TruthCsvError, match="2 つ以上"):                    # 同じ画像の行が 2 つ
        match_truth_counts(imgs, [("a.tif", 1, 2), ("A.TIF", 2, 3)])
    with pytest.raises(TruthCsvError, match="2 つ以上"):                    # 拡張子あり・なしで同じ画像
        match_truth_counts(imgs, [("a.tif", 1, 2), ("a", 2, 3)])
    with pytest.raises(TruthCsvError, match="2 枚以上"):                    # 拡張子なしの行が 2 枚に当たる
        match_truth_counts([Path("s.tif"), Path("s.png")], [("s", 1, 2)])


def test_evaluate_with_truth_csv():
    from cellcounter.training import EVAL_DIR, evaluate_models

    with tempfile.TemporaryDirectory() as d:
        test = _eval_folder(Path(d))
        base = evaluate_models(test, ["good"], log=lambda m: None, segmenter_factory=lambda st: StubSegmenter(),
                               out_dir=Path(d) / "masks_eval")
        # 輪郭から数えた個数と同じ個数を CSV に書けば、結果は同じ
        (test / "truth.csv").write_text("FileName,Count\na.tif,2\nb.tif,1\n", encoding="utf-8")
        logs = []
        res = evaluate_models(test, ["good"], log=logs.append, segmenter_factory=lambda st: StubSegmenter(),
                              truth_csv=test / "truth.csv")
        keys = ["Images", "TrueTotal", "PredTotal", "Diff", "RMSE", "RMSPE_pct", "Slope0", "R2_0"]
        assert {k: res["summaries"][0][k] for k in keys} == {k: base["summaries"][0][k] for k in keys}
        assert res["truth_source"] == "csv" and sorted(res["skipped"]) == ["c.tif", "e.tif"]
        assert not list((test / EVAL_DIR).glob("*__truth.png"))            # 個数だけなので正解の重ね画像はない
        assert any("輪郭のファイルがあっても" in m for m in logs)
        # CSV の個数が優先。輪郭のない画像（e）や下書き（c）も CSV に行があれば評価する。画像のない行は知らせる
        (test / "truth.csv").write_text("file,count\na,4\ne.tif,1\nc.tif,1\nnone.tif,9\n", encoding="utf-8")
        logs = []
        res = evaluate_models(test, ["good"], log=logs.append, segmenter_factory=lambda st: StubSegmenter(),
                              truth_csv=test / "truth.csv")
        s = res["summaries"][0]
        assert s["Images"] == 3 and s["TrueTotal"] == 6 and res["skipped"] == ["b.tif"]
        assert res["csv_extra"] == ["none.tif"] and any("none.tif" in m for m in logs)


def test_count_metrics_by_hand():
    from cellcounter.training import count_metrics

    # 正解 y = [100, 200, 0]、モデル ŷ = [90, 220, 5]
    m = count_metrics([100, 200, 0], [90, 220, 5])
    # RMSE = sqrt((10² + 20² + 5²) / 3) = sqrt(175) = 13.2288
    assert m["RMSE"] == 13.23
    # PE = (ŷ − y) / y（正解 0 個は除く）= [−0.1, +0.1] → RMSPE 10%、平均 0%、SD 10%
    assert m["PE_Images"] == 2
    assert (m["RMSPE_pct"], m["MeanPE_pct"], m["SDPE_pct"]) == (10.0, 0.0, 10.0)
    # 傾き = Σyŷ/Σy² = (9000 + 44000) / 50000 = 1.06
    assert m["Slope0"] == 1.06
    # R² = 1 − Σ(ŷ − 1.06y)² / Σŷ² = 1 − (16² + 8² + 5²) / (90² + 220² + 5²) = 1 − 345/56525
    assert m["R2_0"] == round(1 - 345 / 56525, 4)

    m = count_metrics([100, 50, 80], [90, 60, 80])  # PE = [−0.1, +0.2, 0]（＋ は数え過ぎ）
    pe = np.array([-0.1, 0.2, 0.0])
    assert m["MeanPE_pct"] == round(pe.mean() * 100, 2) and m["SDPE_pct"] == round(pe.std() * 100, 2)
    assert abs(m["RMSPE_pct"] ** 2 - (m["MeanPE_pct"] ** 2 + m["SDPE_pct"] ** 2)) < 0.5  # RMSPE² = 平均² + SD²（四捨五入の分だけずれる）
    # 切片 0 の R² は numpy の lstsq（原点を通る回帰）と、Excel の定義（非中心化の全平方和）で一致する
    x, yh = np.array([100, 50, 80.0]), np.array([90, 60, 80.0])
    b, res, *_ = np.linalg.lstsq(x[:, None], yh, rcond=None)
    assert m["Slope0"] == round(float(b[0]), 4) and m["R2_0"] == round(1 - float(res[0]) / float(yh @ yh), 4)

    m = count_metrics([0, 0], [1, 0])  # 全部 0 個：PE も傾きも出せない
    assert m["PE_Images"] == 0 and m["RMSPE_pct"] == "" and m["Slope0"] == "" and m["RMSE"] == round(0.5 ** 0.5, 2)
    assert count_metrics([], [])["RMSE"] == ""


def test_evaluate_models_counts_only():
    from cellcounter.training import EVAL_DIR, EVAL_HEADER, evaluate_models

    class Over(StubSegmenter):  # 余分なマスクを 1 つ足すモデル
        def segment(self, image):
            m, f = super().segment(image)
            m[-3:, :3] = m.max() + 1
            return m, f

    with tempfile.TemporaryDirectory() as d:
        test = _eval_folder(Path(d))
        got = []
        res = evaluate_models(test, ["good", "over"], log=lambda m: None, on_row=got.append,
                              segmenter_factory=lambda st: StubSegmenter() if st.model_path == "good" else Over())
        assert res["status"] == "completed" and sorted(res["skipped"]) == ["c.tif", "e.tif"]
        by = {s["Model"]: s for s in res["summaries"]}
        assert by["good"]["Images"] == 2 and by["good"]["TrueTotal"] == 3 and by["good"]["Diff"] == 0
        assert by["over"]["PredTotal"] == 5 and by["over"]["Diff"] == 2 and by["over"]["Diff_pct"] == 66.7
        assert by["over"]["MeanAbsDiff_pct"] == 75.0  # (1/2 + 1/1) / 2
        assert by["good"]["RMSE"] == 0 and by["good"]["Slope0"] == 1 and by["good"]["R2_0"] == 1
        assert by["over"]["RMSE"] == 1.0 and by["over"]["MeanPE_pct"] == 75.0  # 数え過ぎは＋
        assert len(got) == 4 and got[0]["Model"] == "good"
        out = test / EVAL_DIR
        rows = list(csv.DictReader(open(out / "evaluation.csv", encoding="utf-8-sig")))
        assert len(rows) == 4 and list(rows[0].keys()) == EVAL_HEADER  # 個数だけ（AP などはない）
        assert (out / "evaluation_summary.csv").exists()
        assert {p.name for p in out.glob("*.png")} == {
            "a__truth.png", "b__truth.png", "a__good.png", "b__good.png", "a__over.png", "b__over.png"}

        # 1 つ目の画像のあとで停止 → そこまでの結果を保存
        n = {"r": 0}
        res = evaluate_models(test, ["good"], log=lambda m: None, on_row=lambda r: n.__setitem__("r", n["r"] + 1),
                              should_stop=lambda: n["r"] >= 1, segmenter_factory=lambda st: StubSegmenter(),
                              save_overlay=False)
        assert res["status"] == "cancelled" and res["summaries"][0]["Images"] == 1


def test_evaluate_warns_about_training_images():
    """学習に使った画像（画素が同じなら名前・圧縮が違っても）が評価用にあれば知らせる。止めはしない。"""
    import tifffile

    from cellcounter.training import evaluate_models, find_training_overlap, training_image_dirs

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        test = _eval_folder(d)
        root = d / "学習用"
        (root / "train").mkdir(parents=True)
        a = tifffile.imread(str(test / "a.tif"))
        tifffile.imwrite(str(root / "train" / "renamed.tif"), a, compression="zlib")  # 名前と圧縮が違う同じ画像
        tifffile.imwrite(str(root / "train" / "renamed_masks.tif"), np.zeros_like(a))  # 正解は比べない
        tifffile.imwrite(str(root / "train" / "other.tif"), synthetic_image(centers=((30, 30),)))
        logs = []
        res = evaluate_models(test, ["good"], log=logs.append, segmenter_factory=lambda st: StubSegmenter(),
                              train_dirs=[root], save_overlay=False)
        assert res["status"] == "completed" and res["overlap_checked"]
        assert res["overlap"] == [("a.tif", "renamed.tif")]   # 正解のない c・e は評価しないので対象外
        assert any("学習に使った画像が 1 枚" in m for m in logs)
        assert res["summaries"][0]["Images"] == 2              # 評価そのものは続ける

        # 学習用の画像のフォルダが分からないとき：調べずに、その旨だけ知らせる
        logs.clear()
        res = evaluate_models(test, ["good"], log=logs.append, segmenter_factory=lambda st: StubSegmenter(),
                              save_overlay=False)
        assert res["overlap"] == [] and not res["overlap_checked"]
        assert any("確かめていません" in m for m in logs)

        # 「学習用フォルダ\test」を評価するときは、隣の train/ を自動で見る
        (root / "test").mkdir()
        assert training_image_dirs(root / "test") == [root / "train"]
        assert training_image_dirs(test, [root / "train", root]) == [root / "train"]  # 重複は 1 つに
        assert find_training_overlap([test / "b.tif"], [root / "train"]) == []


def test_evaluate_without_truth_fails():
    import tifffile

    from cellcounter.training import evaluate_models

    with tempfile.TemporaryDirectory() as d:
        tifffile.imwrite(str(Path(d) / "x.tif"), synthetic_image())
        try:
            evaluate_models(d, [""], segmenter_factory=lambda st: StubSegmenter(), log=lambda m: None)
        except FileNotFoundError as e:
            assert "正解のある画像がありません" in str(e)
        else:
            raise AssertionError("正解がなければ失敗するはず")


def test_saved_seg_is_unconfirmed_and_not_collected():
    """「_seg.npy を保存」の出力は未確認の目印付き → そのままでは学習に入らない。"""
    import shutil

    import tifffile

    from cellcounter.training import collect_training, is_prefill

    saved = _no_cellpose()  # 簡易形式で保存する経路
    try:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            tifffile.imwrite(str(src / "a.tif"), synthetic_image())
            run_batch(Settings(input_dir=str(src), save_seg=True), lambda k, **kw: None,
                      segmenter_factory=lambda st: StubSegmenter())
            seg = src / "results" / "a_seg.npy"
            assert is_prefill(seg)
            shutil.copyfile(src / "a.tif", src / "results" / "a.tif")  # 画像が隣にあっても
            try:
                collect_training([src / "results"], src / "set", log=lambda m: None)
            except ValueError as e:
                assert "下書きのまま 1 枚" in str(e)
            else:
                raise AssertionError("未確認の _seg.npy は学習に使わないはず")
    finally:
        _restore_cellpose(saved)


def test_train_settings_like_cellpose_gui():
    """学習タブ③：initial model の一覧・自動のモデル名・入力値の検証・学習に使う画像の一覧。"""
    from datetime import datetime

    import tifffile

    from cellcounter.config import TrainSettings
    from cellcounter.training import (
        available_models, check_train_settings, collect_training, default_model_name, parse_train_params,
        training_images, write_seg_npy,
    )

    assert default_model_name(datetime(2026, 12, 18, 0, 10, 43)) == "cp4_20261218_001043"
    d0 = TrainSettings()
    from cellcounter.segmenter import default_cellpose_model

    assert (d0.base_model, d0.learning_rate, d0.weight_decay, d0.n_epochs) == (default_cellpose_model(), 1e-5, 0.1, 100)

    assert parse_train_params("1e-05", "0.1", "100") == (1e-5, 0.1, 100)
    for args, key in ((("abc", "0.1", "100"), "learning_rate"), (("1e-5", "", "100"), "weight_decay"),
                      (("1e-5", "0.1", "1.5"), "n_epochs")):
        try:
            parse_train_params(*args)
        except ValueError as e:
            assert key in str(e)
        else:
            raise AssertionError(args)

    with tempfile.TemporaryDirectory() as d:
        models = Path(d) / "models"
        models.mkdir()
        for n in ("cpsam", "cpsam_v2", "cpdino", "my_model", "other"):
            (models / n).write_bytes(b"x")
        (models / "gui_models.txt").write_text("other\nmissing_model\n", encoding="utf-8")
        names = available_models(models)
        assert names[0] == default_cellpose_model()             # Cellpose の既定が先頭
        assert "cpsam" in names                                 # cpsam も一覧に残る
        assert "my_model" in names and "other" in names         # ~/.cellpose/models と gui_models.txt
        assert "missing_model" not in names and "gui_models.txt" not in names
        assert names.count("cpsam") == 1 and "cpdino" not in names  # 重複なし・dinov3 がなければ cpdino は出さない

        # 学習に使う画像の一覧（ファイル名と輪郭の数）
        exp, out = Path(d) / "exp", Path(d) / "set"
        exp.mkdir()
        m = np.zeros((20, 20), np.int32)
        m[2:6, 2:6], m[10:15, 10:15] = 1, 2
        for i in range(5):
            tifffile.imwrite(str(exp / f"s{i}.tif"), np.zeros((20, 20), np.uint16))
            write_seg_npy(exp / f"s{i}_seg.npy", m, exp / f"s{i}.tif")
            dat = np.load(str(exp / f"s{i}_seg.npy"), allow_pickle=True).item()
            dat.pop("cellcounter_prefill")
            np.save(str(exp / f"s{i}_seg.npy"), dat, allow_pickle=True)
        res = collect_training([exp], out, 0.2, log=lambda x: None)
        rows = training_images(out)
        assert len(rows) == res["n_train"] and all(n == 2 for _, n in rows)
        (out / "training_set.csv").unlink()  # CSV がなくてもマスクから数える
        assert sorted(training_images(out)) == sorted(rows)

        # 数値の範囲の検証
        for kw, key in (({"learning_rate": 0}, "learning_rate"), ({"weight_decay": -1}, "weight_decay"),
                        ({"n_epochs": 0}, "n_epochs")):
            try:
                check_train_settings(TrainSettings(train_dir=str(out), model_name="m", **kw), models)
            except ValueError as e:
                assert key in str(e)
            else:
                raise AssertionError(kw)


def test_default_cellpose_model():
    """Cellpose の既定のモデルを、インストールされた models.py から読む（版で違う）。"""
    from cellcounter.segmenter import cellpose_builtin_models, default_cellpose_model

    v42 = '''
MODEL_NAMES = ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]

class CellposeModel():
    def __init__(self, gpu=False, pretrained_model="cpsam_v2", model_type=None,
                 diam_mean=None):
        pass
'''
    v40 = '''
class CellposeModel():
    def __init__(self, gpu=False, pretrained_model="cpsam", model_type=None):
        pass
'''
    assert default_cellpose_model(v42) == "cpsam_v2"
    assert cellpose_builtin_models(v42) == ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]
    assert default_cellpose_model(v40) == "cpsam"
    assert cellpose_builtin_models(v40)[0] == "cpsam"
    assert default_cellpose_model("") == "cpsam"   # Cellpose がない・読めない → cpsam
    try:
        import cellpose  # noqa: F401
        from cellpose.models import MODEL_NAMES  # 実物とも合うこと

        assert cellpose_builtin_models() == list(MODEL_NAMES)
    except ImportError:
        pass


def test_resolve_model():
    from cellcounter.segmenter import resolve_model

    with tempfile.TemporaryDirectory() as d:
        models = Path(d) / "models"
        models.mkdir()
        (models / "mymodel").write_bytes(b"x")
        f = Path(d) / "直接指定"
        f.write_bytes(b"x")
        assert resolve_model("", models) == ""
        assert resolve_model(str(f), models) == str(f)                  # 存在するファイル
        assert resolve_model(f'"{f}"', models) == str(f)                # 前後の " は取る
        assert resolve_model("mymodel", models) == str(models / "mymodel")  # ~/.cellpose/models の名前
        assert resolve_model("cpsam", models) == "cpsam"                # 組み込み
        try:
            resolve_model("nothing", models)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("存在しないモデル")


def test_cli_train_options():
    from cellcounter.cli import _build_parser, _train_settings_from_args

    a = _build_parser().parse_args(["train", "set", "--name", "m1", "--epochs", "5", "--cpu", "--no-install"])
    ts = _train_settings_from_args(a)
    assert (ts.model_name, ts.n_epochs, ts.use_gpu, ts.install) == ("m1", 5, False, False)
    from cellcounter.segmenter import default_cellpose_model

    assert ts.base_model == default_cellpose_model()  # 出発点の既定は Cellpose の既定
    assert ts.learning_rate == 1e-5 and ts.weight_decay == 0.1
    ts = _train_settings_from_args(_build_parser().parse_args(["train", "set"]))
    assert ts.model_name.startswith("cp4_")  # 名前を省略すると Cellpose と同じ形の自動名
    a = _build_parser().parse_args(["evaluate", "t", "--model", "m1", "--compare", "cpsam"])
    assert (a.model, a.compare) == ("m1", "cpsam")
    a = _build_parser().parse_args(["evaluate", "t"])
    assert (a.model, a.compare) == ("", None)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")


def test_mark_removed_by_real_cellpose_save():
    """本物の Cellpose の画面で保存すると「未確認」の目印が消え、②で保存済みとして取り込まれる。

    Cellpose（GUI 込み）が入っていない環境では飛ばす。Cellpose の版が上がって保存の仕方が
    変わったとき（知らない項目を書き残すようになった等）に気づくためのテスト。
    """
    import logging
    import warnings

    QtWidgets = pytest.importorskip("PySide6.QtWidgets", reason="PySide6 がない")
    cpgui = pytest.importorskip("cellpose.gui.gui", reason="Cellpose の GUI（cellpose[gui]）がない")
    cpio = pytest.importorskip("cellpose.gui.io")
    MainW, QApplication = cpgui.MainW, QtWidgets.QApplication
    import tifffile

    from cellcounter.training import PREFILL_KEY, collect_training, is_prefill, write_seg_npy

    warnings.filterwarnings("ignore")
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "drafts"
        folder.mkdir()
        yy, xx = np.mgrid[:128, :128]
        masks = np.zeros((128, 128), np.int32)
        for i, (cy, cx) in enumerate(((30, 30), (30, 90), (90, 40), (95, 95)), start=1):
            masks[(yy - cy) ** 2 + (xx - cx) ** 2 <= 12 ** 2] = i
        img = (np.where(masks > 0, 3000, 300) + np.random.default_rng(0).normal(0, 30, masks.shape)).astype(np.uint16)
        n = 4
        for name in ("saved", "edited", "draft"):
            tifffile.imwrite(str(folder / f"{name}.tif"), img)
            write_seg_npy(folder / f"{name}_seg.npy", masks, folder / f"{name}.tif")
            assert is_prefill(folder / f"{name}_seg.npy")

        def counts(seg):
            m = np.load(str(seg), allow_pickle=True).item()["masks"]
            return len(np.unique(m)) - 1

        # (a) 開いただけでは消えない → Ctrl+S（File > Save masks と同じ処理）で消える。輪郭はそのまま
        w = MainW(image=str(folder / "saved.tif"), logger=logging.getLogger("cp"))
        app.processEvents()
        assert w.ncells == n and is_prefill(folder / "saved_seg.npy")
        cpio._save_sets(w)
        assert not is_prefill(folder / "saved_seg.npy") and counts(folder / "saved_seg.npy") == n
        w.close()

        # (b) 輪郭を 1 つ消すと（Ctrl + クリックと同じ処理）、自動保存で消える
        w = MainW(image=str(folder / "edited.tif"), logger=logging.getLogger("cp"))
        app.processEvents()
        w.remove_cell(1)
        assert not is_prefill(folder / "edited_seg.npy") and counts(folder / "edited_seg.npy") == n - 1
        w.close()
        assert PREFILL_KEY in np.load(str(folder / "draft_seg.npy"), allow_pickle=True).item()

        # ② では保存した 2 枚だけを取り込み、開いていない下書きは使わない
        res = collect_training([folder], Path(d) / "set", 0.0, log=lambda m: None)
        assert res["n_train"] == 2 and res["n_prefill"] == 1 and res["prefill"] == ["draft_seg.npy"]


def test_column_fitter():
    """表の列の幅の共通部品：手で変えられ、手で変えるまでは内容に合わせ、「内容に合わせる」で自動に戻る。"""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", reason="PySide6 がない")
    from cellcounter.gui.tables import ColumnFitter

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    t = QtWidgets.QTableWidget(0, 3)
    t.resize(900, 300)
    cols = ColumnFitter(t)
    hh = t.horizontalHeader()
    assert all(hh.sectionResizeMode(c) == QtWidgets.QHeaderView.ResizeMode.Interactive for c in range(3))

    def add(name):
        r = t.rowCount()
        t.insertRow(r)
        for c, v in enumerate((name, "10", "+2")):
            t.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        cols.fit()

    add("とても長いファイル名_" * 6 + ".tif")
    assert hh.sectionSize(0) >= t.sizeHintForColumn(0)  # 手で変えるまでは内容に合わせる
    assert hh.length() >= t.viewport().width()  # 余った幅はファイル名の列へ
    hh.resizeSection(0, 80)  # 手で狭める
    assert not cols.auto
    add("b.tif")
    assert hh.sectionSize(0) == 80  # 行が増えても手で決めた幅のまま
    cols.fit(force=True)  # 右クリックの「列の幅を内容に合わせる」／新しく実行したとき
    assert cols.auto and hh.sectionSize(0) >= t.sizeHintForColumn(0)
    t.deleteLater()
    app.processEvents()


def test_gui_tables_columns_resizable():
    """画面のすべての表（解析の結果、③の学習に使う画像、④の評価）の列の幅を手で変えられる。"""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", reason="PySide6 がない")
    from PySide6.QtCore import Qt

    from cellcounter.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        tables = w.findChildren(QtWidgets.QTableWidget)
        assert len(tables) >= 3
        Mode = QtWidgets.QHeaderView.ResizeMode
        for t in tables:
            hh = t.horizontalHeader()
            assert all(hh.sectionResizeMode(c) == Mode.Interactive for c in range(t.columnCount())), t
            assert hh.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu  # 右クリックで内容に合わせる
        tab = w.train_tab
        tab.resize(1200, 700)
        tab.eval_labels = ["m"]
        tab.eval_cols.fit(force=True)
        tab._add_eval_row({"Model": "m", "FileName": "x" * 80 + ".tif", "TrueCount": 10, "PredCount": 12,
                           "Diff": 2, "Diff_pct": 20.0})
        assert tab.table.horizontalHeader().sectionSize(0) >= tab.table.sizeHintForColumn(0)
    finally:
        w.deleteLater()
        app.processEvents()
