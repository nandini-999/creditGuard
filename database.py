import sqlite3
from datetime import datetime


DB_NAME = "fraud_history.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def init_db():
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_time REAL,
            amount REAL,
            prediction INTEGER,
            fraud_probability REAL,
            risk_level TEXT,
            result TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_transaction(
    transaction_time,
    amount,
    prediction,
    fraud_probability,
    risk_level,
    result
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO transactions (
            transaction_time,
            amount,
            prediction,
            fraud_probability,
            risk_level,
            result,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        transaction_time,
        amount,
        prediction,
        fraud_probability,
        risk_level,
        result,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()


def get_transactions():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            transaction_time,
            amount,
            prediction,
            fraud_probability,
            risk_level,
            result,
            created_at
        FROM transactions
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows