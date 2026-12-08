"""アカウント単位の機能状態と教材 owner_link の永続化テスト。"""

from __future__ import annotations

import sqlite3

import pytest

from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore


@pytest.fixture()
def store() -> DataStore:
    db = Database.in_memory()
    db.init_schema()
    store = DataStore(db)
    seed_default_data(store)
    return store


@pytest.fixture()
def family_id() -> str:
    return "family_home"


def make_child(store: DataStore, family_id: str, nickname: str) -> str:
    return store.create_child(family_id=family_id, nickname=nickname).id


def test_feature_state_roundtrip(store: DataStore, family_id: str) -> None:
    child_id = make_child(store, family_id, "あゆ")

    assert store.get_feature_state(child_id, "learn", "preference") is None
    store.set_feature_state(child_id, "learn", "preference", {"library": "matplotlib"})
    assert store.get_feature_state(child_id, "learn", "preference") == {"library": "matplotlib"}

    store.set_feature_state(child_id, "learn", "preference", {"library": "sklearn"})
    assert store.get_feature_state(child_id, "learn", "preference") == {"library": "sklearn"}

    store.delete_feature_state(child_id, "learn", "preference")
    assert store.get_feature_state(child_id, "learn", "preference") is None


def test_feature_states_isolated_per_account_and_feature(store: DataStore, family_id: str) -> None:
    ayu = make_child(store, family_id, "あゆ")
    rin = make_child(store, family_id, "りん")

    store.set_feature_state(ayu, "learn", "draft", {"idea": "robot"})
    store.set_feature_state(rin, "learn", "draft", {"idea": "space"})
    store.set_feature_state(ayu, "music", "draft", {"idea": "song"})

    assert store.get_feature_state(ayu, "learn", "draft") == {"idea": "robot"}
    assert store.get_feature_state(rin, "learn", "draft") == {"idea": "space"}
    assert store.get_feature_state(ayu, "music", "draft") == {"idea": "song"}
    assert store.get_feature_state(ayu, "learn", "missing", "default") == "default"


def test_list_feature_states(store: DataStore, family_id: str) -> None:
    child_id = make_child(store, family_id, "あゆ")
    store.set_feature_state(child_id, "learn", "b", 2)
    store.set_feature_state(child_id, "learn", "a", 1)
    store.set_feature_state(child_id, "other", "z", 9)

    assert store.list_feature_states(child_id, "learn") == {"a": 1, "b": 2}
    assert store.list_feature_states(child_id, "none") == {}


def test_feature_states_cascade_on_child_delete(store: DataStore, family_id: str) -> None:
    child_id = make_child(store, family_id, "あゆ")
    store.set_feature_state(child_id, "learn", "preference", {})

    store.delete_child(child_id)
    rows = store.db.query("SELECT * FROM feature_states WHERE child_id = ?", (child_id,))
    assert rows == []


def test_migration_adds_owner_column_to_legacy_db(tmp_path) -> None:
    """owner_link 導入前の DB ファイルにも init_schema で列が足される。"""
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE learning_materials (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            data TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    conn.execute(
        "INSERT INTO learning_materials (id, title, data) VALUES ('legacy1', '昔のコース', '{}')"
    )
    conn.commit()
    conn.close()

    db = Database(path)
    db.init_schema()
    db.init_schema()  # 冪等

    columns = {row["name"] for row in db.query("PRAGMA table_info(learning_materials)")}
    assert "owner_child_id" in columns
    row = db.query_one("SELECT id, owner_child_id FROM learning_materials WHERE id = 'legacy1'")
    assert row is not None
    assert row["owner_child_id"] is None
    db.close()
