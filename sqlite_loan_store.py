import sqlite3


class SQLiteLoanStore:

    def __init__(self, db_path: str):
        self.db_path = db_path

    def init_db(self) -> None:
        # 创建贷款申请表
        conn=sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute('''CREATE TABLE IF NOT EXISTS loan_applications (
                application_id TEXT PRIMARY KEY NOT NULL,
                loan_type TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL)
                ''')
            conn.commit()
        finally:
            conn.close()

    def seed_demo_data(self) -> None:
        # 插入三条模拟贷款申请记录
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            data_to_insert = [
                ('LN1001', '个人消费贷款', '审核中', '2026-11-25'),
                ('LN1002', '住房贷款', '已通过', '2026-11-24'),
                ('LN1003', '个人经营贷款', '已拒绝', '2026-11-23')
            ]
            cursor.executemany('''INSERT OR IGNORE INTO loan_applications VALUES (?,?,?,?)''', data_to_insert)
            conn.commit()
        finally:
            conn.close()

    def get_application(
        self,
        application_id: str
    ) -> dict | None:
        # 根据贷款申请编号查询记录
        conn=sqlite3.connect(self.db_path)
        conn.row_factory=sqlite3.Row
        try:
            cursor = conn.cursor()
            cursor.execute('''SELECT * FROM loan_applications WHERE application_id = ?''', (application_id,))
            result = cursor.fetchone()
            if result is None:
                return None
            else:
                return dict(result)
        finally:
            conn.close()

if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    from pathlib import Path

    with TemporaryDirectory() as tmp_dir:
        db_path = str(Path(tmp_dir) / "loan_test.db")
        store = SQLiteLoanStore(db_path)

        store.init_db()
        store.init_db()

        store.seed_demo_data()
        store.seed_demo_data()

        result = store.get_application("LN1001")

        assert result["status"] == "审核中"

        assert store.get_application(
            "LN1002"
        )["status"] == "已通过"

        assert store.get_application(
            "LN1003"
        )["status"] == "已拒绝"

        assert store.get_application("LN9999") is None

        assert store.get_application(
            "' OR 1=1 --"
        ) is None

        print("所有检查通过")
