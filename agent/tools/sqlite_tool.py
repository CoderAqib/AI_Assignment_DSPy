
import sqlite3

class SQLiteTool:
    def __init__(self, db_path="e:\PycharmProjects\AI_Assignment_DSPy\data\northwind.sqlite"):
        self.db_path = db_path

    def execute(self, sql):
        result = {"columns": [], "rows": [], "error": None}
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(sql)
                result["columns"] = [desc[0] for desc in cursor.description] if cursor.description else []
                result["rows"] = cursor.fetchall()
        except Exception as e:
            result["error"] = str(e)
        return result

    def get_schema(self):
        schema = {}
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = [row[0] for row in cursor.fetchall()]
                for table in tables:
                    cursor.execute(f"PRAGMA table_info('{table}');")
                    columns = [col[1] for col in cursor.fetchall()]
                    schema[table] = columns
        except Exception as e:
            schema["error"] = str(e)
        return schema
