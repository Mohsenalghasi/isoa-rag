"""Tests for database connection and query helpers."""
import importlib
import sqlite3

import pytest


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Fresh database with the real schema, in a temp folder."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    import src.iosa.database.db as db_module
    importlib.reload(db_module)
    db_module.init_db()
    return db_module


def test_init_creates_tables(db):
    conn = sqlite3.connect(db.DB_PATH)
    tables = {t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"equipment", "incidents", "maintenance_logs"} <= tables


def test_run_query_returns_dicts(db):
    result = db.run_query("SELECT 1 AS value")
    assert result == [{"value": 1}]


def test_run_query_bad_sql_returns_empty(db):
    assert db.run_query("SELECT * FROM nonexistent_table_xyz") == []


def test_run_query_cannot_write(db):
    """LLM-written SQL must not be able to change data."""
    db.run_query("DROP TABLE equipment")
    conn = sqlite3.connect(db.DB_PATH)
    still_there = conn.execute(
        "SELECT name FROM sqlite_master WHERE name='equipment'"
    ).fetchone()
    conn.close()
    assert still_there is not None
