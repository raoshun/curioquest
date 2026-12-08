"""学習教材 (生成コース) の恒久保存。

一度生成したコースは `learning_materials` テーブルに JSON で保存し、
サーバー再起動後もホームの一覧から復習できるようにする。
生成ジョブの進捗管理は coursegen.GeneratedCourses のままメモリ内。
"""

from __future__ import annotations

import json
from typing import Any

from curioquest.db.database import Database
from curioquest.learn.curriculum import Cell, Course, Lesson


def course_from_dict(data: dict[str, Any]) -> Course:
    """Course.to_dict() の逆変換。"""
    return Course(
        title=str(data.get("title", "")),
        description=str(data.get("description", "")),
        library=str(data.get("library", "")),
        lessons=[
            Lesson(
                id=str(lesson.get("id", "")),
                title=str(lesson.get("title", "")),
                objective=str(lesson.get("objective", "")),
                cells=[
                    Cell(kind=str(cell.get("kind", "markdown")), source=str(cell.get("source", "")))
                    for cell in lesson.get("cells", [])
                ],
            )
            for lesson in data.get("lessons", [])
        ],
    )


class LearningMaterials:
    """保存済み教材のリポジトリ (SQLite)。スレッドセーフ (Database がロック)。"""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save(self, course_id: str, course: Course, owner: str | None = None) -> None:
        payload = course.to_dict()
        row = self._db.query_one("SELECT id FROM learning_materials WHERE id = ?", (course_id,))
        if row is None:
            self._db.execute(
                "INSERT INTO learning_materials (id, title, description, data, owner_child_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (course_id, payload["title"], payload["description"], json.dumps(payload), owner),
            )
        else:
            # 再保存でも生成者 (owner) は変えない
            self._db.execute(
                "UPDATE learning_materials SET title = ?, description = ?, data = ? WHERE id = ?",
                (payload["title"], payload["description"], json.dumps(payload), course_id),
            )

    def owner_of(self, course_id: str) -> str | None:
        """教材の生成アカウント。教材がなければ None。"""
        row = self._db.query_one(
            "SELECT owner_child_id FROM learning_materials WHERE id = ?", (course_id,)
        )
        return row["owner_child_id"] if row is not None else None

    def list(self, limit: int = 100, viewer: str | None = None) -> list[dict[str, Any]]:
        """ビューアから見えている教材一覧。

        非公開 (他アカウント生成) を除外する: viewer なしはレガシー共有教材 (owner NULL) だけ、
        viewer ありは自分の教材 + 共有教材。
        """
        if viewer is None:
            where = "WHERE owner_child_id IS NULL"
            params: tuple[Any, ...] = (limit,)
        else:
            where = "WHERE owner_child_id IS NULL OR owner_child_id = ?"
            params = (viewer, limit)
        rows = self._db.query(
            f"""
            SELECT id, title, description, created_at,
                   json_extract(data, '$.library') AS library,
                   (SELECT COUNT(*) FROM json_each(json_extract(data, '$.lessons'))) AS lesson_count
            FROM learning_materials
            {where}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            params,
        )
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "description": row["description"],
                "library": row["library"] or "",
                "lessonCount": row["lesson_count"],
                "createdAt": row["created_at"],
                "static": False,
            }
            for row in rows
        ]

    def load(self, course_id: str) -> Course | None:
        row = self._db.query_one("SELECT data FROM learning_materials WHERE id = ?", (course_id,))
        if row is None:
            return None
        return course_from_dict(json.loads(row["data"]))

    def delete(self, course_id: str) -> None:
        self._db.execute("DELETE FROM learning_materials WHERE id = ?", (course_id,))
