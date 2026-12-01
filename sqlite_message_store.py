import sqlite3

class SQLiteMessageStore:

    def __init__(self, db_path: str = "chat_messages.db"):
        self.db_path = db_path

    def init_db(self) -> None:
        conn=sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys=on")
        try:
            cursor = conn.cursor()
            cursor.execute('''CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )''')
            # 级联删除，父表删除，自动删除子表上的关联数据
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )''')
            conn.commit()
        finally:
            conn.close()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str
    ) -> None:
        conn=sqlite3.connect(self.db_path)
        conn.execute('pragma foreign_keys=on')
        try:
            cursor = conn.cursor()
            cursor.execute('''
            INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)
            ''', (session_id, role, content))
            conn.commit()
        finally:
            conn.close()

    def get_messages(
            self,
            session_id: str,
            limit: int=10,
            offset: int=0
    ) -> list[dict[str, str]]:
        conn=sqlite3.connect(self.db_path)
        conn.row_factory=sqlite3.Row   # 每行都能按列名访问
        conn.execute('''pragma foreign_keys=on''')
        try:
            cursor = conn.cursor()
            cursor.execute('''
            SELECT role,content from messages
            WHERE session_id = ?
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            ''', (session_id,limit,offset))
            rows = cursor.fetchall()  # list[sqlite3.Row]
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def create_session(self, session_id: str) -> None:
        conn=sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys=on")
        try:
            cursor = conn.cursor()
            cursor.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)"
                           , (session_id,)) # 已存在就静默跳过
            conn.commit()
        finally:
            conn.close()

    def get_recent_messages(
            self,
            session_id: str,
            limit: int = 10
    ) -> list[dict[str, str]]:
        conn=sqlite3.connect(self.db_path)
        conn.execute('''pragma foreign_keys=on''')
        conn.row_factory=sqlite3.Row
        try:
            cursor = conn.cursor()
            cursor.execute('''
            SELECT role,content FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ? ''', (session_id,limit))
            rows = cursor.fetchall()  # list[sqlite3.Row]
            rows=[dict(row) for row in rows]
            return rows[::-1]
        finally:
            conn.close()

    def save_turn(
            self,
            session_id: str,
            question: str,
            answer: str
    ) -> None:
        conn=sqlite3.connect(self.db_path)
        conn.execute('''pragma foreign_keys=on''')
        try:
            cursor = conn.cursor()
            cursor.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)"
                           , (session_id,))  # 已存在就静默跳过
            cursor.execute('''
            INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)''', (session_id, 'user', question))
            cursor.execute('''
            INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)''', (session_id, 'assistant', answer))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_session(self, session_id: str) -> bool:
        conn=sqlite3.connect(self.db_path)
        conn.execute('''pragma foreign_keys=on''')
        try:
            cursor = conn.cursor()
            cursor.execute('''
            DELETE FROM sessions WHERE session_id = ?''', (session_id,))
            deleted_rows=cursor.rowcount
            conn.commit()
            if deleted_rows > 0:
                return True
            else:
                return False
        finally:
            conn.close()


if __name__ == '__main__':
    store = SQLiteMessageStore("test_messages.db")
    store.init_db()
    store.create_session("A")

    store.save_turn("A", "你好", "你好！")

    print(store.get_messages("A"))
