"""setup.bat（tools/setup_env.py）の判断のテスト。実際のインストールはしない。

いちばん大事なのは「すでに使える環境がある PC では、何も入れず、何も変えない」こと。
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import setup_env as se  # noqa: E402


class FakeRunner(se.Runner):
    """確認の答えを決め打ちし、実行しようとしたコマンドを記録するだけ。"""

    def __init__(self, answer: bool):
        super().__init__(yes=False, dry_run=False)
        self.answer, self.asked, self.ran = answer, [], []

    def ask(self, question):
        self.asked.append(question)
        return self.answer

    def run(self, cmd):
        self.ran.append(cmd)


def _cand(label, cellpose=None, pyside6=False, exe=None):
    c = se.Candidate(label, [exe or f"C:/{label}/python.exe"])
    c.info = {"python": "3.12.0", "executable": exe or f"C:/{label}/python.exe",
              "cellpose": cellpose, "pyside6": pyside6, "torch": "2.0"}
    return c


def _setup(monkeypatch, tmp, launcher, others=(), answer=True, pin=None):
    """cmd_setup を、PC を調べずに決めた候補で動かす。"""
    monkeypatch.setattr(se, "PIN_FILE", Path(tmp) / "python_path.txt")
    monkeypatch.setattr(se, "VENV", Path(tmp) / ".venv")
    if pin:
        (Path(tmp) / "python_path.txt").write_text(pin + "\n", encoding="utf-8")
    monkeypatch.setattr(se, "launcher_candidates", lambda isolated=False: list(launcher))
    monkeypatch.setattr(se, "other_conda_envs", lambda isolated=False: list(others))
    monkeypatch.setattr(se, "probe", lambda c: c)
    monkeypatch.setattr(se, "describe", lambda c, with_gpu=True: c.path)
    created = []
    monkeypatch.setattr(se, "create_or_complete_venv", lambda r, cpu, repair=False: created.append(cpu) or 0)
    r = FakeRunner(answer)
    args = type("A", (), {"isolated": False, "cpu": False, "repair": False})()
    rc = se.cmd_setup(args, r)
    return rc, r, created


def test_existing_environment_is_left_alone(monkeypatch):
    """Cellpose と PySide6 が揃った環境があれば、聞きもせず、何も実行せず、.venv も作らない。"""
    with tempfile.TemporaryDirectory() as d:
        venv = se.Candidate(".venv", ["C:/x/.venv/Scripts/python.exe"])  # .venv はない
        conda = _cand("conda", cellpose="4.2.1", pyside6=True)
        rc, r, created = _setup(monkeypatch, d, [venv, conda, _cand("py")])
        assert rc == 0 and r.asked == [] and r.ran == [] and created == []
        assert not (Path(d) / "python_path.txt").exists()


def test_existing_environment_any_gpu_is_left_alone(monkeypatch):
    """GPU の種類（AMD の ROCm 版など）では判断しない：揃っていればそのまま。"""
    with tempfile.TemporaryDirectory() as d:
        amd = _cand("amd_env", cellpose="4.2.1", pyside6=True)
        amd.info["torch"] = "2.9.1+rocm7.2.1"
        rc, r, created = _setup(monkeypatch, d, [amd])
        assert rc == 0 and r.ran == [] and created == []


def test_partial_environment_only_gets_pyside6(monkeypatch):
    """Cellpose はあるが PySide6 がない → 聞いてから PySide6 だけを入れる。.venv は作らない。"""
    with tempfile.TemporaryDirectory() as d:
        venv = se.Candidate(".venv", ["C:/x/.venv/Scripts/python.exe"])
        part = _cand("conda", cellpose="4.2.1", pyside6=False)
        rc, r, created = _setup(monkeypatch, d, [venv, part], answer=True)
        assert rc == 0 and len(r.asked) == 1 and created == []
        assert r.ran == [["C:/conda/python.exe", "-m", "pip", "install", "PySide6"]]  # torch・cellpose は入れない

        rc, r, created = _setup(monkeypatch, d, [venv, part], answer=False)  # いいえ → 何もしない
        assert rc == 1 and r.ran == [] and created == []


def test_partial_conda_env_elsewhere_is_pinned(monkeypatch):
    """CellCounter.bat が探さない conda 環境に PySide6 を足したら、python_path.txt に書く。"""
    with tempfile.TemporaryDirectory() as d:
        venv = se.Candidate(".venv", ["C:/x/.venv/Scripts/python.exe"])
        other = _cand("myenv", cellpose="4.2.1", pyside6=False)
        rc, r, created = _setup(monkeypatch, d, [venv], others=[other], answer=True)
        assert rc == 0 and r.ran[0][-1] == "PySide6"
        assert (Path(d) / "python_path.txt").read_text(encoding="utf-8").strip() == "C:/myenv/python.exe"


def test_nothing_found_creates_venv_only_then(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        venv = se.Candidate(".venv", ["C:/x/.venv/Scripts/python.exe"])
        rc, r, created = _setup(monkeypatch, d, [venv, se.Candidate("py", ["py"])])
        assert rc == 0 and created == [False] and r.ran == []


def test_pinned_python(monkeypatch):
    """python_path.txt の Python が使えればそのまま。使えなければ何もせずに止まる（勝手に作らない）。"""
    with tempfile.TemporaryDirectory() as d:
        good, bad = _cand("pinned", cellpose="4.2.1", pyside6=True), _cand("broken")  # broken: Cellpose なし
        monkeypatch.setattr(se, "normalize_python_path", lambda p: Path(p))
        monkeypatch.setattr(se, "Candidate", lambda label, cmd: good if "pinned" in cmd[0] else bad)
        rc, r, created = _setup(monkeypatch, d, [], pin="C:/pinned/python.exe")
        assert rc == 0 and r.ran == [] and created == []
        rc, r, created = _setup(monkeypatch, d, [], pin="C:/broken/python.exe")
        assert rc == 1 and r.ran == [] and created == []


def test_no_base_python_tells_setup_bat(monkeypatch):
    """.venv を作る Python がなければ、何も聞かず、実行せず、専用の終了コードを返す（setup.bat が uv を案内する）。"""
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(se, "VENV", Path(d) / ".venv")
        monkeypatch.setattr(se, "find_base_python", lambda: None)
        monkeypatch.setattr(se, "gpu_names", lambda: [])
        monkeypatch.setattr(se, "has_nvidia_smi", lambda: False)
        r = FakeRunner(True)
        assert se.create_or_complete_venv(r, cpu=False) == se.NO_BASE_PYTHON == 3
        assert r.asked == [] and r.ran == []


def test_setup_bat_is_ascii_and_texts_exist():
    """setup.bat に日本語を書くと cmd が行を読み違えることがあるので、案内は tools/setup_text に置く。"""
    root = Path(se.__file__).resolve().parent
    bat = (root.parent / "setup.bat").read_bytes()
    assert bat.isascii()
    names = re.findall(r"%TEXT%\\(\w+\.txt)", bat.decode("ascii"))
    assert names and all((root / "setup_text" / n).is_file() for n in names)


def test_pip_plan_and_gpu_kind():
    plan = se.pip_plan("py", "nvidia", cpu=False)
    assert ["py", "-m", "pip", "install", "torch", "torchvision", "--index-url", se.CUDA_INDEX] in plan
    assert plan[-1][-1] == "cellpose[gui]" and "-e" in plan[-1]          # CUDA 版のあとに本体
    assert all("--index-url" not in c for c in se.pip_plan("py", "nvidia", cpu=True))
    assert all("--index-url" not in c for c in se.pip_plan("py", "amd", cpu=False))
    assert se.gpu_kind(["NVIDIA Quadro P1000"], False) == "nvidia"
    assert se.gpu_kind(["AMD Radeon RX 7900 XTX"], False) == "amd"
    assert se.gpu_kind(["Intel(R) UHD Graphics"], False) == "none"
    assert se.gpu_kind([], True) == "nvidia"


def test_py_list_and_pin_file():
    text = (" -V:3.12[-64] *   C:\\Program Files\\Python312\\python.exe\n"
            " -V:3.14          C:\\Py314\\python.exe\n"
            " -3.11-64        C:\\Py311\\python.exe\n"
            " -V:VisualStudio\\cellpose C:\\conda\\envs\\cellpose\\python.exe\n")
    assert se.parse_py_list(text) == [((3, 12), "C:\\Program Files\\Python312\\python.exe"),
                                      ((3, 14), "C:\\Py314\\python.exe"), ((3, 11), "C:\\Py311\\python.exe")]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "python_path.txt"
        assert se.read_pin(p) is None
        p.write_text('\n  "C:\\env\\python.exe"  \n', encoding="utf-8-sig")
        assert se.read_pin(p) == "C:\\env\\python.exe"
        env = Path(d) / "env"
        (env / "Scripts").mkdir(parents=True)
        (env / "Scripts" / "python.exe").write_bytes(b"")
        assert se.normalize_python_path(str(env)) == env / "Scripts" / "python.exe"  # フォルダでもよい
