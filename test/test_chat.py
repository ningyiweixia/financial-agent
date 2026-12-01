"""测试真实 SQLite 操作： 使用 tmp_path + monkeypatch。
测试路由的状态码和响应格式： 使用 dependency_overrides 注入 FakeStore 或 FakeClient。
测试 LLM 调用失败返回 502： 使用 dependency_overrides 注入一个会抛出异常的 FakeClient"""

import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import dependencies
from main import app,create_app
from config import Settings

pytestmark = pytest.mark.usefixtures("stub_embedding_model")

# tmp_path当前测试的临时目录
def test_app_startup_initializes_db(tmp_path):
    test_db = tmp_path / "test_db.db"
    app=create_app(settings=Settings(db_path=str(test_db)))
    with TestClient(app) as client:    # 这样的测试方法触发lifespan
        conn=sqlite3.connect(str(test_db))
        cursor=conn.cursor()
        try:
            cursor.execute("""SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'sessions'""")
            result=cursor.fetchone()
        finally:
            conn.close()
    assert result[0]=="sessions"

def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("DB_PATH",'first.db')
    settings1=Settings()
    monkeypatch.setenv("DB_PATH",'second.db')
    settings2=Settings()
    assert settings1.db_path=='first.db'
    assert settings2.db_path=='second.db'

def test_app_isolation():
    app1=create_app()
    app2=create_app()
    assert app1 is not app2
    app1.state.status_code=200
    assert hasattr(app1.state,'status_code')  # 判断一个对象是否具有指定属性或方法
    assert not hasattr(app2.state,'status_code')

def test_database_isolation(tmp_path):
    test1_db=tmp_path / "test1.db"
    test2_db=tmp_path / "test2.db"

    app1=create_app(settings=Settings(db_path=str(test1_db)))
    with TestClient(app1) as client:
        assert app1.state.store.db_path==str(test1_db)

    app2=create_app(settings=Settings(db_path=str(test2_db)))
    with TestClient(app2) as client:
        assert app2.state.store.db_path==str(test2_db)
    assert test1_db.exists()
    assert test2_db.exists()
