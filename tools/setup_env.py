"""CellCounter の環境づくり（setup.bat から呼ばれる）。

方針（すでに環境が整っている PC では、何も壊さず、何も変えない）:
  1. 使う Python を CellCounter.bat と同じ順に探す（python_path.txt → .venv → conda の cellpose 環境 → py → python）。
     cellpose と PySide6 が揃っていれば、何も入れずに終わる（GPU の種類では判断しない）。
  2. cellpose はあるが PySide6 がない Python があれば、新しく作らずに「PySide6 だけ追加するか」を聞く。
  3. どれもなければ、確認してから CellCounter フォルダの .venv だけを作る。
     NVIDIA の GPU があれば CUDA 版の PyTorch、それ以外は CPU 版。
  既存の conda 環境やほかの Python に pip install するのは、2 で「はい」と答えたときだけ。

使い方:
  setup.bat              上の手順
  setup.bat use <パス>   使う Python を python_path.txt に固定する（python.exe か環境のフォルダ）
  setup.bat repair       .venv だけを作り直す（確認あり）
  setup.bat check        いま CellCounter.bat が使う Python と GPU を表示するだけ
  オプション: --yes（確認をすべて「はい」）、--cpu（GPU があっても CPU 版）、--dry-run（実行せずに表示だけ）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # CellCounter フォルダ
VENV = ROOT / ".venv"
PIN_FILE = ROOT / "python_path.txt"
SUPPORTED = ((3, 10), (3, 11), (3, 12), (3, 13))    # PyTorch・Cellpose が対応する Python
PREFERRED = (3, 12)
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"  # CUDA 12.6 版（Cellpose 4.2 で動作確認済み）
AMD_GUIDE = ("https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/"
             "windows/install-pytorch.html")
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

PROBE = r"""
import importlib.util, importlib.metadata as m, json, sys
def v(p):
    try: return m.version(p)
    except Exception: return None
print(json.dumps({"python": sys.version.split()[0], "executable": sys.executable,
    "cellpose": (v("cellpose") or "?") if importlib.util.find_spec("cellpose") else None,
    "pyside6": importlib.util.find_spec("PySide6") is not None, "torch": v("torch")}))
"""


def say(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- Python の候補
@dataclass
class Candidate:
    label: str              # 表示用（どこで見つけたか）
    cmd: list[str]          # 実行するコマンド（例 ["C:\\...\\python.exe"] や ["py"]）
    info: dict | None = None

    @property
    def path(self) -> str:
        return (self.info or {}).get("executable") or " ".join(self.cmd)

    @property
    def complete(self) -> bool:
        return bool(self.info and self.info.get("cellpose") and self.info.get("pyside6"))

    @property
    def partial(self) -> bool:
        return bool(self.info and self.info.get("cellpose") and not self.info.get("pyside6"))


def read_pin(pin_file: Path | None = None) -> str | None:
    """python_path.txt の 1 行目（空行・引用符は除く）。"""
    pin_file = pin_file or PIN_FILE
    if not pin_file.is_file():
        return None
    for line in pin_file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip().strip('"')
        if line:
            return line
    return None


def normalize_python_path(p: str) -> Path:
    """python.exe のパスか、環境のフォルダ（conda の環境・venv）を受け取り、python.exe のパスにする。"""
    path = Path(p.strip().strip('"')).expanduser()
    if path.is_dir():
        for sub in ("python.exe", "Scripts/python.exe", "bin/python3", "bin/python"):
            if (path / sub).is_file():
                return path / sub
    return path


def launcher_candidates(isolated: bool = False) -> list[Candidate]:
    """CellCounter.bat と同じ順の候補（python_path.txt を除く）。"""
    env = os.environ
    c = [Candidate(".venv（CellCounter フォルダ）", [str(VENV / "Scripts" / "python.exe")])]
    if isolated:  # テスト用：PC のほかの Python を見ない
        return c
    for base, label in ((env.get("USERPROFILE", ""), "%USERPROFILE%\\miniconda3"),
                        (env.get("USERPROFILE", ""), "%USERPROFILE%\\anaconda3"),
                        (env.get("LOCALAPPDATA", ""), "%LOCALAPPDATA%\\miniconda3"),
                        (env.get("ProgramData", ""), "%ProgramData%\\miniconda3")):
        if base:
            name = label.split("\\")[-1]
            c.append(Candidate(f"conda の cellpose 環境（{label}）", [str(Path(base) / name / "envs" / "cellpose" / "python.exe")]))
    c.append(Candidate("py ランチャー", ["py"]))
    c.append(Candidate("PATH の python", ["python"]))
    return c


def other_conda_envs(isolated: bool = False) -> list[Candidate]:
    """CellCounter.bat が探さない conda 環境（名前が cellpose 以外）。"""
    if isolated:
        return []
    env = os.environ
    roots = []
    for base in (env.get("USERPROFILE"), env.get("LOCALAPPDATA"), env.get("ProgramData")):
        if base:
            roots += [Path(base) / "miniconda3", Path(base) / "anaconda3"]
    out = []
    for r in roots:
        envs = r / "envs"
        if not envs.is_dir():
            continue
        for e in sorted(envs.iterdir()):
            exe = e / "python.exe"
            if e.name.lower() != "cellpose" and exe.is_file():
                out.append(Candidate(f"conda の環境 {e.name}", [str(exe)]))
    return out


def probe(cand: Candidate) -> Candidate:
    """候補の Python で、cellpose・PySide6 の有無を調べる（torch は読み込まないので速い）。"""
    exe = cand.cmd[0]
    if os.sep in exe or "/" in exe:
        if not Path(exe).is_file():
            return cand
    else:
        found = shutil.which(exe)
        # Microsoft Store の「python」の入り口（WindowsApps）は実行するとストアが開くので使わない
        if found is None or "windowsapps" in found.lower():
            return cand
    try:
        r = subprocess.run([*cand.cmd, "-c", PROBE], capture_output=True, text=True, timeout=60,
                           creationflags=CREATE_NO_WINDOW)
        if r.returncode == 0:
            cand.info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return cand


def env_summary(cmd: list[str]) -> dict:
    """python -m cellcounter info の結果（GPU の名前など）。少し時間がかかる（torch を読み込む）。"""
    envv = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    try:
        r = subprocess.run([*cmd, "-m", "cellcounter", "info"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300, env=envv,
                           creationflags=CREATE_NO_WINDOW)
        return json.loads(r.stdout)
    except Exception as e:
        return {"error": str(e)}


def describe(cand: Candidate, with_gpu: bool = True) -> str:
    i = cand.info or {}
    s = f"{cand.path}（Python {i.get('python')}, Cellpose {i.get('cellpose')}"
    if with_gpu:
        e = env_summary(cand.cmd)
        gpu = e.get("device_name") if e.get("gpu_available") else "なし（CPU で動きます）"
        s += f", GPU: {gpu}"
    return s + "）"


# ---------------------------------------------------------------- GPU
def gpu_names() -> list[str]:
    """PC の GPU の名前（Windows のみ）。"""
    if sys.platform != "win32":
        return []
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_VideoController).Name"],
                           capture_output=True, text=True, timeout=30, creationflags=CREATE_NO_WINDOW)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def has_nvidia_smi() -> bool:
    if shutil.which("nvidia-smi"):
        return True
    return Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe").is_file()


def gpu_kind(names: list[str], nvidia_smi: bool) -> str:
    """"nvidia"（CUDA 版を入れる）／"amd"（CPU 版＋案内）／"none"。"""
    if nvidia_smi or any("nvidia" in n.lower() for n in names):
        return "nvidia"
    if any(("amd" in n.lower() or "radeon" in n.lower()) for n in names):
        return "amd"
    return "none"


# ---------------------------------------------------------------- 確認・実行
class Runner:
    def __init__(self, yes: bool, dry_run: bool):
        self.yes, self.dry_run = yes, dry_run

    def ask(self, question: str) -> bool:
        if self.yes:
            say(f"{question} [Y/N] Y（--yes）")
            return True
        if self.dry_run:
            say(f"{question} [Y/N] （--dry-run：「はい」として、実行する内容だけ表示します）")
            return True
        while True:
            try:
                a = input(f"{question} [Y/N] ").strip().lower()
            except EOFError:
                return False
            if a in ("y", "yes", "はい"):
                return True
            if a in ("n", "no", "いいえ", ""):
                return False

    def run(self, cmd: list[str]) -> None:
        say("  > " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        if self.dry_run:
            return
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"失敗しました（終了コード {r.returncode}）。上のメッセージを確認してください。")


def pip_plan(py: str, kind: str, cpu: bool) -> list[list[str]]:
    """新しい環境（.venv）に入れる pip のコマンド。CUDA 版 torch を先に入れ、そのあと残りを入れる。"""
    cmds = [[py, "-m", "pip", "install", "--upgrade", "pip"]]
    if kind == "nvidia" and not cpu:
        cmds.append([py, "-m", "pip", "install", "torch", "torchvision", "--index-url", CUDA_INDEX])
    # CellCounter 本体（cellpose・PySide6 など）と、Cellpose の画面（学習タブの「Cellpose で開いて直す」で使う）
    cmds.append([py, "-m", "pip", "install", "-e", str(ROOT), "cellpose[gui]"])
    return cmds


def parse_py_list(text: str) -> list[tuple[tuple[int, int], str]]:
    """「py -0p」の出力から（版, python.exe のパス）を取り出す。

    新しい形 " -V:3.12 *        C:\\Program Files\\Python312\\python.exe" と
    古い形 " -3.12-64        C:\\...\\python.exe" の両方に対応（パスに空白があってもよい）。
    """
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*-(?:V:)?(\d+)\.(\d+)\S*\s+(?:\*\s+)?(\S.*?python\.exe)\s*$", line, re.I)
        if m:
            out.append(((int(m.group(1)), int(m.group(2))), m.group(3)))
    return out


def find_base_python() -> list[str] | None:
    """.venv を作るための Python（3.12 を優先。py ランチャー → この Python → PATH の python）。"""
    found: list[tuple[tuple[int, int], list[str]]] = []
    if shutil.which("py"):
        try:
            r = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=30,
                               creationflags=CREATE_NO_WINDOW)
            found += [(v, [p]) for v, p in parse_py_list(r.stdout) if v in SUPPORTED]
        except Exception:
            pass
    me = (sys.version_info.major, sys.version_info.minor)
    if me in SUPPORTED and sys.prefix == sys.base_prefix:
        found.append((me, [sys.executable]))
    if not found:
        return None
    found.sort(key=lambda x: (x[0] != PREFERRED, -x[0][1]))
    return found[0][1]


# ---------------------------------------------------------------- 各コマンド
def cmd_check(args) -> int:
    pinned = read_pin()
    cands = []
    if pinned:
        cands.append(Candidate("python_path.txt", [str(normalize_python_path(pinned))]))
    cands += launcher_candidates(args.isolated)
    for c in cands:
        probe(c)
        if c.complete:
            say(f"CellCounter.bat は次の Python を使います：{c.label}")
            say("  " + describe(c))
            return 0
    say("cellpose と PySide6 が揃った Python は見つかりませんでした。setup.bat を実行してください。")
    return 1


def cmd_use(args, r: Runner) -> int:
    exe = normalize_python_path(args.path)
    c = probe(Candidate("指定された Python", [str(exe)]))
    if not c.info:
        say(f"Python を実行できません：{exe}")
        return 1
    if c.partial:
        say(f"この Python には Cellpose はありますが、PySide6 がありません：{c.path}")
        if not r.ask("この環境に PySide6 だけを追加しますか？（PyTorch・Cellpose には触りません）"):
            return 1
        r.run([str(exe), "-m", "pip", "install", "PySide6"])
    elif not c.complete:
        say(f"この Python には Cellpose がありません：{c.path}")
        return 1
    if r.dry_run:
        say(f"（--dry-run）python_path.txt に {c.path} を書きます")
        return 0
    PIN_FILE.write_text(c.path + "\n", encoding="utf-8")
    say(f"python_path.txt に保存しました。CellCounter.bat はこの Python を使います：{c.path}")
    return 0


def create_or_complete_venv(r: Runner, cpu: bool, repair: bool = False) -> int:
    names = gpu_names()
    kind = gpu_kind(names, has_nvidia_smi())
    exists = (VENV / "Scripts" / "python.exe").is_file()
    if exists and not repair:
        base = [str(VENV / "Scripts" / "python.exe")]
        say(f"CellCounter フォルダの .venv に、足りないものを入れます：{VENV}")
    else:
        base_py = find_base_python()
        if base_py is None:
            say("新しい環境を作るための Python（3.10〜3.13）が見つかりません。")
            say("python.org から Python 3.12 を入れてから（「py launcher」も入れる）、もう一度 setup.bat を実行してください。")
            say("  https://www.python.org/downloads/windows/")
            return 1
        base = base_py
    gpu_txt = ", ".join(names) or "不明"
    plan_torch = {"nvidia": "CUDA 版（NVIDIA の GPU を使う）", "amd": "CPU 版（AMD の GPU は下の案内を参照）",
                  "none": "CPU 版"}[kind]
    if cpu:
        plan_torch = "CPU 版（--cpu）"
    vpy = str(VENV / "Scripts" / "python.exe")
    say("")
    say("次のことを行います：")
    if repair and exists:
        say(f"  - いまの .venv を削除して作り直す：{VENV}（ほかのフォルダ・環境には触りません）")
    if not exists or repair:
        say(f"  - CellCounter フォルダに .venv を作る：{VENV}（Python: {base[0]}）")
    say(f"  - PyTorch：{plan_torch}（GPU: {gpu_txt}）")
    say("  - Cellpose・PySide6 など CellCounter に必要なものを入れる（ダウンロード 数百 MB〜3 GB、数分〜数十分）")
    say("  - ほかの Python や conda の環境には、何も入れません")
    if not r.ask("進めますか？"):
        say("何もせずに終わります。")
        return 1
    if repair and exists and not r.dry_run:
        shutil.rmtree(VENV)
    if repair or not exists:
        r.run([*base, "-m", "venv", str(VENV)])
    for cmd in pip_plan(vpy, kind, cpu):
        r.run(cmd)
    if r.dry_run:
        return 0
    say("")
    c = probe(Candidate(".venv", [vpy]))
    if not c.complete:
        say("インストールが完了していません。上のエラーを確認して、setup.bat repair を試してください。")
        return 1
    e = env_summary([vpy])
    say(f"できました：Python {e.get('python')}, Cellpose {e.get('cellpose')}, PyTorch {e.get('torch')}, "
        f"実行デバイス {e.get('device_name')}")
    if kind == "nvidia" and not cpu and not e.get("gpu_available"):
        say("注意：NVIDIA の GPU がありますが、使えていません。NVIDIA のドライバを新しくしてから、"
            "setup.bat repair を実行してください。")
    if kind == "amd":
        say("AMD の GPU を使う場合（試験的・対応 GPU は限られます）：AMD の公式手順で、"
            f".venv に ROCm 版の PyTorch を入れてください。{AMD_GUIDE}")
        say(f"  （手順の pip は {vpy} -m pip として実行します）")
    say("CellCounter.bat をダブルクリックすると起動します。")
    return 0


def cmd_setup(args, r: Runner) -> int:
    # 1. python_path.txt
    pinned = read_pin()
    if pinned:
        c = probe(Candidate("python_path.txt", [str(normalize_python_path(pinned))]))
        if c.complete:
            say("すでに使える環境があります（python_path.txt で指定）：")
            say("  " + describe(c))
            say("セットアップは不要です。何も変更していません。")
            return 0
        say(f"python_path.txt の Python が使えません：{pinned}")
        say("python_path.txt を直すか削除してから、もう一度実行してください。何も変更していません。")
        return 1

    # 2. CellCounter.bat と同じ順に探す
    cands = [probe(c) for c in launcher_candidates(args.isolated)]
    for c in cands:
        if c.complete:
            say(f"すでに使える環境があります（{c.label}）：")
            say("  " + describe(c))
            say("セットアップは不要です。何も変更していません。")
            return 0

    venv_c = cands[0]
    if not args.repair and not venv_c.info:
        # 3. cellpose はあるが PySide6 がない（.venv 以外）
        others = [probe(c) for c in other_conda_envs(args.isolated)]
        for c in cands[1:] + others:
            if c.partial:
                say(f"Cellpose が入っている環境がありますが、PySide6 がありません（{c.label}）：")
                say("  " + describe(c, with_gpu=False))
                if r.ask("この環境に PySide6 だけを追加しますか？（PyTorch・Cellpose には触りません）"):
                    r.run([*c.cmd, "-m", "pip", "install", "PySide6"])
                    if c in others and not r.dry_run:
                        PIN_FILE.write_text(probe(c).path + "\n", encoding="utf-8")
                        say(f"CellCounter.bat が探さない場所なので、python_path.txt に保存しました：{c.path}")
                    say("終わりました。CellCounter.bat をダブルクリックすると起動します。")
                    return 0
                say("何もせずに終わります（新しい環境を作る場合は setup.bat new を実行してください）。")
                return 1
        # 4. 揃っているが CellCounter.bat が探さない conda 環境
        for c in others:
            if c.complete:
                say(f"Cellpose と PySide6 が揃った環境があります（{c.label}）：")
                say("  " + describe(c))
                if r.ask("CellCounter でこの環境を使うように、python_path.txt に保存しますか？"):
                    if not r.dry_run:
                        PIN_FILE.write_text(c.path + "\n", encoding="utf-8")
                    say("保存しました。CellCounter.bat をダブルクリックすると起動します。")
                    return 0
                say("この環境は使いません。")
                break

    # 5. .venv を作る（あれば足りないものだけ入れる）
    return create_or_complete_venv(r, args.cpu, repair=args.repair)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="setup.bat", description="CellCounter の環境づくり")
    ap.add_argument("action", nargs="?", default="setup", choices=["setup", "use", "repair", "check", "new"])
    ap.add_argument("path", nargs="?", help="use のときの Python のパス")
    ap.add_argument("--yes", action="store_true", help="確認をすべて「はい」にする")
    ap.add_argument("--cpu", action="store_true", help="GPU があっても CPU 版の PyTorch にする")
    ap.add_argument("--dry-run", action="store_true", help="実行せずに、行う内容だけ表示する")
    ap.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)  # テスト用：PC のほかの Python を見ない
    args = ap.parse_args(argv)
    args.isolated = args.isolated or os.environ.get("CELLCOUNTER_SETUP_ISOLATED") == "1"
    args.repair = args.action == "repair"
    r = Runner(args.yes, args.dry_run)
    if args.action == "check":
        return cmd_check(args)
    if args.action == "use":
        if not args.path:
            say("使い方：setup.bat use <python.exe のパス または 環境のフォルダ>")
            return 2
        return cmd_use(args, r)
    if args.action == "new":  # 既存の環境を使わず、.venv を作る（または足りないものを入れる）
        return create_or_complete_venv(r, args.cpu)
    if args.repair and not (VENV / "Scripts" / "python.exe").is_file():
        say(".venv はまだありません。通常の setup.bat を実行してください。")
        return 1
    if args.repair:
        return create_or_complete_venv(r, args.cpu, repair=True)
    return cmd_setup(args, r)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\n中止しました。")
        sys.exit(130)
