
from pathlib import Path
import sqlite3
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "scan_history.db"

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            prediction TEXT NOT NULL,
            risk_score REAL,
            explanation TEXT,
            scanned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return connection

def save_prediction(url, prediction, risk_score, explanation):
    connection = get_connection()
    label = "Phishing" if prediction == 0 else "Likely Legitimate"

    connection.execute(
        """
        INSERT INTO scans (url, prediction, risk_score, explanation)
        VALUES (?, ?, ?, ?)
        """,
        (url, label, risk_score, explanation)
    )

    connection.commit()
    connection.close()

def get_history():
    connection = get_connection()

    data = pd.read_sql_query(
        """
        SELECT id, scanned_at, url, prediction, risk_score
        FROM scans
        ORDER BY id DESC
        """,
        connection
    )

    connection.close()
    return data

def delete_scan(scan_id):
    connection = get_connection()

    connection.execute(
        "DELETE FROM scans WHERE id = ?",
        (int(scan_id),)
    )

    connection.commit()
    connection.close()

def delete_all_history():
    connection = get_connection()

    connection.execute("DELETE FROM scans")

    connection.commit()
    connection.close()
