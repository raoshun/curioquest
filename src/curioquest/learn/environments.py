"""レッスン用カーネルの実行環境 (ライブラリ単位のバーチャル-env)レジストリ。

サーバー自身の venv に教材のライブラリ (pymc など) が限られるため、
ライブラリ専用の venv を ~/.curioquest/learn-envs/<library> に作成して
カーネルをそのインタプリタで起動できるようにする。
インストールは重いのでバックグラウンドジョブ化し、UI が進度をpollできる。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

# pip のパッケージ名と import 名が違う代表的なライブラリ。
IMPORT_NAME_OVERRIDES = {
    "scikit-learn": "sklearn",
    "opencv-python": "cv2",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "beautifulsoup4": "bs4",
    "matplotlib": "matplotlib",
    "microsoft-copilot-sdk": "copilot",
}

# 表示名そのままでは pip に通らない代表的なライブラリのエイリアス。
# キーは括弧除去・小文字化・空白正規化後の表示名。
PACKAGE_ALIASES = {
    "scikit learn": "scikit-learn",
    "beautiful soup": "beautifulsoup4",
    "beautifulsoup": "beautifulsoup4",
    "opencv": "opencv-python",
    "opencv python": "opencv-python",
    "pytorch": "torch",
    "py torch": "torch",
}

# インストール可能な pip specifier (PEP 508 のごく一部: 名前 + extras + 版指定)。
_PIP_SPEC_RE = re.compile(
    r"[a-z0-9][a-z0-9._-]*"  # 配布名
    r"(\[[a-z0-9,._ -]+\])?"  # extras
    r"(\s*(===|==|!=|<=|>=|~=|<|>)\s*[a-z0-9.*+!_-]+)*"  # 版指定
    r"$",
    re.IGNORECASE,
)

ENV_ROOT_ENV = "CURIOQUEST_LEARN_ENV_DIR"
DEFAULT_ROOT = Path.home() / ".curioquest" / "learn-envs"

STATUS_ABSENT = "absent"
STATUS_PREPARING = "preparing"
STATUS_READY = "ready"
STATUS_ERROR = "error"


def pip_spec(library: str) -> str:
    """シラバスのライブラリ名を pip に渡せる specifier へ正規化する。

    LLM が生成したコースの library は "Microsoft Copilot SDK (Python)" のような
    表示名のことがあり、そのままでは uv/pip のパーサに弾かれる。
    括弧 parts を落とし、版指定を含まないスペース区切り名は hyphen 連結する。
    インストールに使えない名前は ValueError。
    """
    text = re.sub(r"\s*\([^()]*\)", " ", library or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError(f"'{library}' は Python パッケージ名として認識できませんでした")
    key = text.lower()
    if key in PACKAGE_ALIASES:
        return PACKAGE_ALIASES[key]
    if not re.search(r"[<>=!~]", text):
        # 版指定なしは表示名とみなす。括弧 parts は名前に密着させ、残りのスペースを hyphen 連結する
        name, sep, extras = text.partition("[")
        name = "-".join(name.lower().split())
        text = (name + sep + re.sub(r"\s+", "", extras)) if sep else name
    if not _PIP_SPEC_RE.fullmatch(text):
        raise ValueError(
            f"'{library}' はインストール可能なパッケージ名ではありません。"
            "PyPI の配布名 (例: scikit-learn) を指定してください"
        )
    return text


def _base_name(spec: str) -> str:
    """specifier から配布名 (extras / 版指定を除く小文字名) を取り出す。"""
    return re.split(r"[\[<>=!;]", spec.strip(), maxsplit=1)[0].strip().lower()


def import_name(library: str) -> str:
    """pip specifier から import するモジュール名を推定する。不正名は空文字。"""
    try:
        base = _base_name(pip_spec(library))
    except ValueError:
        return ""
    return IMPORT_NAME_OVERRIDES.get(base, base.replace("-", "_"))


def env_segment(library: str) -> str:
    """ディレクトリ名に安全な環境名へ正規化する。"""
    try:
        base = _base_name(pip_spec(library))
    except ValueError:
        base = ""
    return re.sub(r"[^a-z0-9._-]+", "-", base).strip("-") or "default"


@dataclass(frozen=True)
class ResolvedEnvironment:
    """セッションのカーネルを起動すべきインタプリタと環境名。"""

    executable: str
    environment: str


def default_executable_path() -> str:
    return sys.executable


class KernelEnvironments:
    """教材ライブラリごとの venv を管理する。スレッドセーフ (内部ロック)。"""

    def __init__(
        self,
        root: Path | str | None = None,
        default_executable: str | None = None,
        installer=None,
    ) -> None:
        raw_root = root if root is not None else os.environ.get(ENV_ROOT_ENV) or DEFAULT_ROOT
        self.root = Path(raw_root)
        self.default_executable = default_executable or default_executable_path()
        self._installer = installer or self._uv_or_pip_installer
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, str | None]] = {}
        self._import_cache: dict[tuple[str, str], bool] = {}

    # ------------------------------------------------------------ 検索

    def env_dir(self, library: str) -> Path:
        return self.root / env_segment(library)

    def env_executable(self, library: str) -> Path:
        return self.env_dir(library) / "bin" / "python"

    def has_library(self, executable: str, library: str) -> bool:
        """指定インタプリタでライブラリが import できるか (結果はキャッシュ)。"""
        module = import_name(library)
        key = (executable, module)
        with self._lock:
            cached = self._import_cache.get(key)
        if cached is not None:
            return cached
        code = (
            "import importlib.util, sys\n"
            "try:\n"
            "    found = importlib.util.find_spec(sys.argv[1]) is not None\n"
            "except (ImportError, ValueError):\n"
            "    found = False\n"
            "sys.exit(0 if found else 1)"
        )
        try:
            proc = subprocess.run(
                [executable, "-c", code, module], capture_output=True, timeout=30, check=False
            )
            found = proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            found = False
        with self._lock:
            self._import_cache[key] = found
        return found

    def resolve(self, library: str) -> ResolvedEnvironment | None:
        """カーネルを起動するインタプリタを選ぶ。

        サーバー環境に既にあればそれを優先 (インストール不要)。
                なければ準備済みの専用 venv を使う。どちらも無ければ None。
        """
        name = env_segment(library)
        if not library.strip():
            return ResolvedEnvironment(executable=self.default_executable, environment="default")
        if self.has_library(self.default_executable, library):
            return ResolvedEnvironment(executable=self.default_executable, environment="default")
        exe = self.env_executable(library)
        if self._is_ready(name) and exe.exists():
            return ResolvedEnvironment(executable=str(exe), environment=name)
        return None

    def list_statuses(self) -> list[dict[str, str | None]]:
        entries: dict[str, dict[str, str | None]] = {
            "default": {
                "environment": "default",
                "library": "サーバー環境",
                "status": STATUS_READY,
                "executable": self.default_executable,
                "error": None,
            }
        }
        if self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                meta = self._read_meta(child)
                if meta is None:
                    continue
                entries[child.name] = {
                    "environment": child.name,
                    "library": str(meta.get("library", child.name)),
                    "status": STATUS_READY,
                    "executable": str(child / "bin" / "python"),
                    "error": None,
                }
        with self._lock:
            self._drop_stale_ready()
            for name, job in self._jobs.items():
                if entries.get(name, {}).get("status") != STATUS_READY:
                    entries[name] = dict(job)
        return list(entries.values())

    # ------------------------------------------------------------ 準備

    def status(self, library: str) -> dict[str, str | None]:
        name = env_segment(library)
        if self._is_ready(name):
            return self._ready_status(name, library)
        with self._lock:
            self._drop_stale_ready()
            job = self._jobs.get(name)
            if job is not None:
                return dict(job)
        return {
            "environment": name,
            "library": library,
            "status": STATUS_ABSENT,
            "executable": None,
            "error": None,
        }

    def ensure(self, library: str) -> dict[str, str | None]:
        """venv が無ければバックグラウンドで作成を開始し、現在の状態を返す。"""
        if self.resolve(library) is not None:
            return self.status(library)
        name = env_segment(library)
        with self._lock:
            self._drop_stale_ready()
            if self._is_ready(name) or name in self._jobs:
                return dict(self._jobs.get(name) or self._ready_status(name, library))
            self._jobs[name] = {
                "environment": name,
                "library": library,
                "status": STATUS_PREPARING,
                "executable": None,
                "error": None,
            }
        thread = threading.Thread(
            target=self._install_worker, args=(name, library), name=f"learn-env-{name}", daemon=True
        )
        thread.start()
        return {
            "environment": name,
            "library": library,
            "status": STATUS_PREPARING,
            "executable": None,
            "error": None,
        }

    def _install_worker(self, name: str, library: str) -> None:
        exe = self.env_executable(library)
        try:
            self.env_dir(library).mkdir(parents=True, exist_ok=True)
            self._installer(str(exe), library)
            meta = {"library": library, "import": import_name(library)}
            self.env_dir(library).joinpath("curioquest-env.json").write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
            self._mark_ready(name, ready=True)
            with self._lock:
                self._import_cache.pop((str(exe), import_name(library)), None)
                self._jobs[name] = {
                    "environment": name,
                    "library": library,
                    "status": STATUS_READY,
                    "executable": str(exe),
                    "error": None,
                }
        except Exception as exc:  # noqa: BLE001 - ジョブ失敗は UI に出す
            shutil.rmtree(self.env_dir(library), ignore_errors=True)
            with self._lock:
                self._jobs[name] = {
                    "environment": name,
                    "library": library,
                    "status": STATUS_ERROR,
                    "executable": None,
                    "error": str(exc),
                }

    def _uv_or_pip_installer(self, executable: str, library: str) -> None:
        """uv があればそれ、無ければ venv+pip でライブラリを入れる。

        library は表示名 (例: "Microsoft Copilot SDK (Python)") のことがあるため、
        uv を呼ぶ前に pip specifier へ正規化する。不正名は実行せず ValueError。
        """
        spec = pip_spec(library)
        env_dir = Path(executable).resolve().parent.parent
        uv = shutil.which("uv")
        if uv:
            self._run([uv, "venv", str(env_dir)])
            self._run([uv, "pip", "install", "--python", executable, spec])
        else:
            self._run([sys.executable, "-m", "venv", str(env_dir)])
            self._run([executable, "-m", "pip", "install", spec])

    @staticmethod
    def _run(cmd: list[str]) -> None:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=False)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"環境の準備に失敗しました ({cmd[0]}): {tail}")

    # ------------------------------------------------------------ 内部状態

    def _drop_stale_ready(self) -> None:
        # ディスクから消えた環境の READY ジョブ記録を破棄する（呼び出し側がロック保持済みのこと）
        stale = [
            name
            for name, job in self._jobs.items()
            if job.get("status") == STATUS_READY and not self._is_ready(name)
        ]
        for name in stale:
            del self._jobs[name]

    def _ready_marker(self, name: str) -> Path:
        return self.root / name / "curioquest-ready"

    def _is_ready(self, name: str) -> bool:
        marker = self._ready_marker(name)
        return marker.is_file() and (self.root / name / "bin" / "python").exists()

    def _mark_ready(self, name: str, ready: bool) -> None:
        if ready:
            self._ready_marker(name).touch()

    def _read_meta(self, env_dir: Path) -> dict | None:
        meta = env_dir / "curioquest-env.json"
        marker = env_dir / "curioquest-ready"
        if not meta.is_file() or not marker.is_file():
            return None
        try:
            return json.loads(meta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def _ready_status(self, name: str, library: str) -> dict[str, str | None]:
        return {
            "environment": name,
            "library": library,
            "status": STATUS_READY,
            "executable": str(self.env_executable(library)),
            "error": None,
        }
