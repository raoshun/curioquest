"""学習セッション管理。

1 セッション = 1 つのノートブックカーネルプロセス。
ブラウザを開き直しても session_id を覚えていれば同じカーネル（変数状態）を
使える。恒久化はせずメモリ上の registry に保持する（ホーム利用で再起動は前提）。
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field

from curioquest.learn.kernel import CellResult, PythonKernel


@dataclass
class KernelSession:
    """学習者 1 人ぶんの対話セッション。"""

    id: str
    kernel: PythonKernel = field(default_factory=PythonKernel)
    # カーネルが属する実行環境 ("default" or ライブラリ別 venv 名)。
    environment: str = "default"
    # セッションを作成したアカウント (child_id)。None は無アカウント利用。
    owner: str | None = None
    cell_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "cellCount": self.cell_count,
            "environment": self.environment,
            "createdAt": self.created_at,
            "lastUsedAt": self.last_used_at,
        }


class LearningSessions:
    """session_id -> KernelSession のレジストリ。HTTP ハンドラから使う。"""

    def __init__(self, idle_timeout_seconds: float = 60 * 60) -> None:
        # 1 時間操作がなかったセッションのカーネルプロセスは回収する。
        # （learn コースは state 再実行前提の UI なので、失くなっても再実行可能）
        self.idle_timeout_seconds = idle_timeout_seconds
        self._sessions: dict[str, KernelSession] = {}
        self._lock = threading.Lock()

    def create(
        self, executable: str | None = None, environment: str = "default", owner: str | None = None
    ) -> KernelSession:
        self.gc()
        kernel = PythonKernel(executable=executable) if executable else PythonKernel()
        session = KernelSession(
            id=secrets.token_urlsafe(8), kernel=kernel, environment=environment, owner=owner
        )
        with self._lock:
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> KernelSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def execute(self, session_id: str, code: str) -> CellResult:
        """セル実行。結果に No.（In[n]）を付けるための番号も進める。"""
        session = self._require(session_id)
        try:
            result = session.kernel.execute(code)
        finally:
            session.last_used_at = time.time()
        session.cell_count = session.kernel.cell_count
        return result

    def reset(self, session_id: str) -> KernelSession:
        session = self._require(session_id)
        session.kernel.reset_namespace()
        session.cell_count = 0
        session.last_used_at = time.time()
        return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.kernel.close()

    def gc(self) -> None:
        """アイドル超過セッションのカーネルを止めて削除する。"""
        now = time.time()
        with self._lock:
            stale = [
                session
                for session in self._sessions.values()
                if now - session.last_used_at > self.idle_timeout_seconds
            ]
            for session in stale:
                self._sessions.pop(session.id, None)
        for session in stale:
            session.kernel.close()

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.kernel.close()

    def _require(self, session_id: str) -> KernelSession:
        session = self.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session
