import sqlite3
from pathlib import Path


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "sample.sqlite"

    # Write to a temp file first, then replace so we never leave a half-written file.
    tmp_path = data_dir / "sample.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE departments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                budget_usd REAL
            );

            CREATE TABLE employees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                department_id INTEGER REFERENCES departments(id),
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                salary_usd REAL,
                hired_at TEXT
            );

            CREATE TABLE tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assignee_id INTEGER REFERENCES employees(id),
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                priority TEXT,
                resolution_notes TEXT
            );

            INSERT INTO departments (name, budget_usd) VALUES
                ('Platform', 250000.0),
                ('Data Engineering', 180000.0),
                ('Unallocated Ops', NULL);

            INSERT INTO employees (department_id, full_name, role, salary_usd, hired_at) VALUES
                (1, 'Maya Lin', 'Staff Engineer', 165000.0, '2023-03-15'),
                (1, 'Devon Brooks', 'Backend Engineer', 128000.0, '2024-07-01'),
                (2, 'Priya Nair', 'Data Engineer', 135000.0, '2023-11-10'),
                (NULL, 'Jonas Lind', 'Contractor', NULL, '2025-01-20');

            INSERT INTO tickets (assignee_id, title, status, priority, resolution_notes) VALUES
                (1, 'Investigate slow index scan', 'open', 'high', NULL),
                (2, 'Fix webhook retry backoff', 'closed', 'medium', 'Added jitter and capped retries'),
                (3, 'Backfill nightly warehouse partition', 'in_progress', 'high', NULL),
                (NULL, 'Audit orphaned staging snapshots', 'open', NULL, NULL);
            """
        )
        conn.commit()
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
    finally:
        conn.close()

    tmp_path.replace(db_path)
    print("Created:", db_path.resolve())
    print("Tables:", tables)


if __name__ == "__main__":
    main()