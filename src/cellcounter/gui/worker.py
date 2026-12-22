"""GUI から別プロセスで実行される処理。

推論を別プロセスに分けることで、
  * GUI が固まらない
  * 「強制停止」で推論中でも即座に止められる（プロセスごと終了）
  * モデルはバッチ開始時に 1 回だけ読み込む（旧版は画像ごとに Python を起動・モデル再読込）
"""
from __future__ import annotations

import os
import sys
import traceback


def _ensure_std_streams():
    # pythonw.exe では stdout/stderr が None になり、tqdm 等が落ちるため
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")


def env_check_entry(queue):
    _ensure_std_streams()
    try:
        from ..segmenter import environment_info

        queue.put(("env", {"info": environment_info()}))
    except Exception:
        queue.put(("env", {"info": {"error": traceback.format_exc(), "cellpose_import_ok": False}}))


def train_task_entry(task, payload, queue, stop_event):
    """「学習」タブの各作業（export / collect / train / evaluate）。

    進み具合は ("log", {...}) で送り、評価の行は ("eval_row", {...})、終わったら ("task_done", {...})。
    停止は stop_event（学習中の cellpose 子プロセスもまとめて止める）。
    """
    _ensure_std_streams()

    def emit(kind, **data):
        queue.put((kind, data))

    log = lambda m: emit("log", message=m)  # noqa: E731
    try:
        import logging

        from ..config import Settings, TrainSettings
        from ..segmenter import CellposeSegmenter, LogForwarder
        from .. import training

        logging.getLogger("cellpose").addHandler(LogForwarder(log))
        s = Settings.from_dict(payload.get("settings", {}))
        factory = lambda st: CellposeSegmenter(st, log)  # noqa: E731
        if task == "export":
            s.input_dir = payload["input_dir"]
            res = training.export_training(s, payload["out_dir"], factory, log)
            result = {"written": len(res["written"]), "kept": len(res["kept"]), "out": str(res["out"])}
        elif task == "collect":
            res = training.collect_training(payload["dirs"], payload["out_dir"], payload["test_fraction"], log)
            result = {k: (str(v) if k == "out" else v) for k, v in res.items()}
        elif task == "train":
            ts = TrainSettings(**payload["train_settings"])
            model = training.run_training(ts, log, should_stop=stop_event.is_set)
            result = {"model": str(model), "name": ts.model_name}
        elif task == "evaluate":
            res = training.evaluate_models(payload["test_dir"], payload["models"], s, factory,
                                           log=log, on_row=lambda r: emit("eval_row", row=r),
                                           should_stop=stop_event.is_set,
                                           train_dirs=payload.get("train_dirs", ()),
                                           truth_csv=payload.get("truth_csv") or None)
            result = {"summaries": res["summaries"], "out_dir": str(res["out_dir"]),
                      "skipped": res["skipped"], "status": res["status"],
                      "overlap": res["overlap"], "overlap_checked": res["overlap_checked"],
                      "truth_source": res["truth_source"], "csv_extra": res["csv_extra"]}
        else:
            raise ValueError(f"unknown task: {task}")
        emit("task_done", task=task, result=result)
    except Exception as e:
        emit("task_error", task=task, message=f"{e}", detail=traceback.format_exc())
    finally:
        emit("exit")


def batch_entry(settings_dict, env_info, queue, stop_event):
    _ensure_std_streams()

    def emit(kind, **data):
        queue.put((kind, data))

    try:
        from ..config import Settings
        from ..pipeline import run_batch

        run_batch(Settings.from_dict(settings_dict), emit, stop_event.is_set, env_info=env_info)
    except Exception as e:
        emit("fatal", message=f"{e}\n{traceback.format_exc()}")
    finally:
        emit("exit")
