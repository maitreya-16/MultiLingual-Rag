"""
Load the parents and chunks JSONL files into Neon Postgres.

Setup (PowerShell):
    pip install "psycopg[binary]"
    $env:DATABASE_URL = "postgresql://user:password@host/dbname?sslmode=require"

Run:
    python load_postgres.py

Safe to run again: existing rows are updated, not duplicated.
"""
import json
import os
import pathlib
from dotenv import load_dotenv
load_dotenv()  # load DATABASE_URL from .env if present()

import psycopg

DATABASE_URL = os.environ.get("DATABASE_URL")
CHUNKS_DIR = pathlib.Path("chunks")          # chunks_en.jsonl, parents_en.jsonl, ...
LANGS = ["en", "hi", "mr"]
BATCH_SIZE = 1000

SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    parent_id      text PRIMARY KEY,
    scheme_id      text NOT NULL,
    language       text NOT NULL,
    section        text NOT NULL,
    section_label  text,
    scheme_name    text,
    state          text,
    level          text,
    categories     text[],
    source_url     text,
    chunk_ids      text[],
    n_chunks       int,
    body           text,
    text           text,
    n_chars        int
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       text PRIMARY KEY,
    parent_id      text NOT NULL REFERENCES parents (parent_id),
    scheme_id      text NOT NULL,
    language       text NOT NULL,
    section        text NOT NULL,
    section_label  text,
    part           int,
    n_parts        int,
    scheme_name    text,
    state          text,
    level          text,
    categories     text[],
    source_url     text,
    body           text,
    text           text,
    n_chars        int
);

-- find the children of a parent
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks (parent_id);

-- find the same section of a scheme in another language (e.g. the English version of a Marathi chunk)
CREATE INDEX IF NOT EXISTS idx_chunks_scheme_section_lang  ON chunks  (scheme_id, section, language);
CREATE INDEX IF NOT EXISTS idx_parents_scheme_section_lang ON parents (scheme_id, section, language);
"""

PARENT_COLUMNS = [
    "parent_id", "scheme_id", "language", "section", "section_label", "scheme_name",
    "state", "level", "categories", "source_url", "chunk_ids", "n_chunks",
    "body", "text", "n_chars",
]
CHUNK_COLUMNS = [
    "chunk_id", "parent_id", "scheme_id", "language", "section", "section_label",
    "part", "n_parts", "scheme_name", "state", "level", "categories", "source_url",
    "body", "text", "n_chars",
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def upsert_sql(table, columns, key):
    """INSERT ... ON CONFLICT (key) DO UPDATE, so re-running the script does not fail."""
    placeholders = ", ".join(["%s"] * len(columns))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c != key)
    return (f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT ({key}) DO UPDATE SET {updates}")


def load_file(conn, path, table, columns, key):
    sql = upsert_sql(table, columns, key)
    rows = []
    total = 0
    with conn.cursor() as cur:
        for record in read_jsonl(path):
            rows.append(tuple(record.get(c) for c in columns))
            if len(rows) == BATCH_SIZE:
                cur.executemany(sql, rows)
                total += len(rows)
                rows = []
        if rows:
            cur.executemany(sql, rows)
            total += len(rows)
    conn.commit()
    print(f"  {path.name}: {total} rows")


def main():
    if not DATABASE_URL:
        raise SystemExit("Set DATABASE_URL first, e.g. $env:DATABASE_URL = 'postgresql://...'")

    print("Connecting to Neon...")
    with psycopg.connect(DATABASE_URL, connect_timeout=30) as conn:
        print("Creating tables and indexes if needed...")
        conn.execute(SCHEMA)
        conn.commit()

        # parents first, because chunks point to them
        print("Loading parents...")
        for lang in LANGS:
            load_file(conn, CHUNKS_DIR / f"parents_{lang}.jsonl", "parents", PARENT_COLUMNS, "parent_id")

        print("Loading chunks...")
        for lang in LANGS:
            load_file(conn, CHUNKS_DIR / f"chunks_{lang}.jsonl", "chunks", CHUNK_COLUMNS, "chunk_id")

        print("Row counts in the database:")
        for table in ("parents", "chunks"):
            rows = conn.execute(
                f"SELECT language, count(*) FROM {table} GROUP BY language ORDER BY language"
            ).fetchall()
            print(f"  {table}: " + ", ".join(f"{lang}={n}" for lang, n in rows))


if __name__ == "__main__":
    main()