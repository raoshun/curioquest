"""スキーマ設計方針のテスト。"""

from __future__ import annotations

from curioquest.db import database

SCHEMA = (database._SCHEMA_PATH).read_text(encoding="utf-8")


def test_schema_never_stores_audio() -> None:
    """音声データは STT 後に破棄し、テキストのみ保存する（03-architecture 11）。"""
    lowered = SCHEMA.lower()
    assert "audio" not in lowered
    assert "voice_" not in lowered.replace("voice_engine", "").replace(
        "voice_speaker_id", ""
    ).replace("voice_speed_scale", "").replace("voice_pitch_scale", "")
    assert "blob" not in lowered


def test_all_child_scoped_tables_have_child_id() -> None:
    """子ども固有データには child_id を持たせる (03-architecture 11)。"""
    for table in ("sessions", "messages", "mission_results", "child_stamps", "memories"):
        block = SCHEMA.split(f"CREATE TABLE IF NOT EXISTS {table} (")[1].split(");")[0]
        assert "child_id" in block, table


def test_init_schema_migrates_old_children_table(tmp_path) -> None:
    """旧スキーマ (children.user_type なし) の DB へ init_schema を走らせると
    列が足されて読み書きできること。二重に走らせても安全 (10-adult-expansion 22-3)。"""
    import sqlite3

    from curioquest.db.database import Database
    from curioquest.db.store import DataStore
    from curioquest.domain.models import UserType

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO families (id, name) VALUES ('f1', 'うち')")
    conn.execute(
        "INSERT INTO children (id, family_id, nickname, daily_limit_minutes)"
        " VALUES ('c1', 'f1', 'たろう', 20)"
    )
    # 旧 DB の状態をつくる (実運用の旧 DB にはそもそも列がない)
    conn.execute("ALTER TABLE children DROP COLUMN user_type")
    conn.commit()
    conn.close()

    db = Database(path)
    db.init_schema()
    db.init_schema()  # 冪等

    store = DataStore(db)
    child = store.get_child("c1")
    assert child.user_type is UserType.CHILD  # 既存行は既定値 'child'
    assert child.daily_limit_minutes == 20
    store.update_child("c1", {"user_type": "adult", "daily_limit_minutes": None})
    migrated = store.get_child("c1")
    assert migrated.user_type is UserType.ADULT
    assert migrated.daily_limit_minutes is None
