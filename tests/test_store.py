import pyarrow.parquet as pq

from mkgazette import store


def test_write_compact_search(tmp_path):
    rows = {"pages": [{"sha256": "b" * 64, "page": 2, "issue": "rm-1995-001"}, {"sha256": "b" * 64, "page": 1, "issue": "rm-1995-001"}],
            "page_text": [{"sha256": "b" * 64, "page": 1, "issue": "rm-1995-001", "year": 1995, "text": "Закон за јавните набавки"}]}
    store.write_issue(tmp_path, "rm-1995-001", 1995, rows)
    assert store.done(tmp_path, "rm-1995-001", 1995)
    store.compact(tmp_path, 1995)
    t = pq.read_table(tmp_path / "pages" / "1995.parquet").to_pylist()
    assert [r["page"] for r in t] == [1, 2]
    store.build_search(tmp_path, tmp_path / "search.sqlite")
    import sqlite3
    db = sqlite3.connect(tmp_path / "search.sqlite")
    assert db.execute("SELECT page FROM page_text WHERE page_text MATCH '\"јавните наб\"'").fetchall() == [(1,)]
