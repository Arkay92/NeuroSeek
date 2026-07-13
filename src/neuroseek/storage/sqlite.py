import json, sqlite3
from pathlib import Path
from neuroseek.models import SearchItem

class SQLiteRecordStore:
    def __init__(self, path: str | Path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, text TEXT NOT NULL, metadata TEXT NOT NULL, deleted INTEGER DEFAULT 0)")
    def put(self, item: SearchItem):
        self.connection.execute("INSERT OR REPLACE INTO records(id,text,metadata,deleted) VALUES(?,?,?,0)", (item.id, item.text, json.dumps(item.metadata))); self.connection.commit()
    def put_many(self, items: list[SearchItem]):
        rows = [(item.id, item.text, json.dumps(item.metadata)) for item in items]
        with self.connection:
            self.connection.executemany("INSERT OR REPLACE INTO records(id,text,metadata,deleted) VALUES(?,?,?,0)", rows)
    def get_many(self, ids: list[str]):
        output=[]
        for id in ids:
            row=self.connection.execute("SELECT id,text,metadata FROM records WHERE id=? AND deleted=0",(id,)).fetchone()
            if row: output.append(SearchItem(id=row[0], text=row[1], metadata=json.loads(row[2])))
        return output
    def remove(self, ids: list[str]):
        self.connection.executemany("UPDATE records SET deleted=1 WHERE id=?", ((x,) for x in ids)); self.connection.commit()
