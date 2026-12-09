import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/roadsentinel.db")
LEGACY_JSON = Path("data/incidents.json")
DB_LOCK = threading.RLock()


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with DB_LOCK, get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                location TEXT DEFAULT 'Unspecified Sector',
                filename TEXT DEFAULT '',
                incident_type TEXT,
                confidence REAL,
                severity TEXT,
                detections_json TEXT,
                affected_area_ratio REAL,
                duration_ms INTEGER DEFAULT 0,
                mock INTEGER DEFAULT 0,
                annotated_url TEXT,
                telegram_status TEXT DEFAULT 'unknown',
                sheets_status TEXT DEFAULT 'unknown',
                n8n_status TEXT DEFAULT 'unknown'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS system_metrics (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("INSERT OR IGNORE INTO system_metrics (key, value) VALUES ('total_scans', 0)")
        conn.commit()
    _migrate_legacy_json()


def _migrate_legacy_json():
    if not LEGACY_JSON.exists():
        return
    try:
        items = json.loads(LEGACY_JSON.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return
        with DB_LOCK, get_conn() as conn:
            for item in items:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                conn.execute("""
                    INSERT OR IGNORE INTO incidents (
                        id, timestamp, source, location, filename, incident_type,
                        confidence, severity, detections_json, affected_area_ratio,
                        duration_ms, mock, annotated_url, telegram_status, sheets_status, n8n_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    item.get("id"),
                    item.get("timestamp", datetime.now().isoformat(timespec="seconds")),
                    item.get("source", "Scan"),
                    item.get("location", "Unspecified Sector"),
                    item.get("filename", ""),
                    item.get("incident_type"),
                    item.get("confidence"),
                    (item.get("severity") or "unavailable").lower(),
                    json.dumps(item.get("detections", []), ensure_ascii=False),
                    item.get("affected_area_ratio"),
                    item.get("duration_ms", 0),
                    1 if item.get("mock") else 0,
                    item.get("annotated_url"),
                    item.get("telegram_status", "unknown"),
                    item.get("sheets_status", "unknown"),
                    item.get("n8n_status", "unknown"),
                ))
            conn.commit()
    except Exception:
        pass


def increment_scans(count: int = 1):
    if count <= 0:
        return
    with DB_LOCK, get_conn() as conn:
        conn.execute("UPDATE system_metrics SET value = value + ? WHERE key = 'total_scans'", (count,))
        conn.commit()


def insert_incident(record: dict):
    with DB_LOCK, get_conn() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO incidents (
                id, timestamp, source, location, filename, incident_type,
                confidence, severity, detections_json, affected_area_ratio,
                duration_ms, mock, annotated_url, telegram_status, sheets_status, n8n_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["id"],
            record["timestamp"],
            record.get("source", "Scan"),
            record.get("location") or "Unspecified Sector",
            record.get("filename", ""),
            record.get("incident_type"),
            record.get("confidence"),
            (record.get("severity") or "unavailable").lower(),
            json.dumps(record.get("detections", []), ensure_ascii=False),
            record.get("affected_area_ratio"),
            record.get("duration_ms", 0),
            1 if record.get("mock") else 0,
            record.get("annotated_url"),
            record.get("telegram_status", "unknown"),
            record.get("sheets_status", "unknown"),
            record.get("n8n_status", "unknown"),
        ))
        conn.commit()


def fetch_incidents(limit: int = 500) -> list:
    with DB_LOCK, get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["detections"] = json.loads(d.pop("detections_json") or "[]")
        except Exception:
            d["detections"] = []
        d["mock"] = bool(d.get("mock"))
        result.append(d)
    return result


def get_persistent_stats() -> dict:
    with DB_LOCK, get_conn() as conn:
        scans_row = conn.execute("SELECT value FROM system_metrics WHERE key = 'total_scans'").fetchone()
        total_scans = scans_row["value"] if scans_row else 0
        inc_count = conn.execute("SELECT COUNT(*) AS c FROM incidents").fetchone()["c"]
        high_count = conn.execute("SELECT COUNT(*) AS c FROM incidents WHERE severity IN ('high', 'critical')").fetchone()["c"]
        erp_count = conn.execute("SELECT COUNT(*) AS c FROM incidents WHERE n8n_status = 'success'").fetchone()["c"]
    return {
        "total_scans": max(total_scans, inc_count),
        "incidents_detected": inc_count,
        "high_severity": high_count,
        "erp_tickets": erp_count,
    }


def get_persistent_logs(limit: int = 25) -> list:
    logs = []
    for item in fetch_incidents(limit=limit):
        ts = item.get("timestamp", "")
        short_time = ts.split("T")[1][:8] if "T" in ts else ts
        loc = item.get("location") or "Unspecified Sector"
        status = f"{loc} · Telegram {item.get('telegram_status', 'unknown')}, Sheets {item.get('sheets_status', 'unknown')}, n8n {item.get('n8n_status', 'unknown')}"
        logs.append({
            "time": short_time,
            "incident_type": item.get("incident_type") or "unknown",
            "confidence": item.get("confidence") or 0.0,
            "severity": item.get("severity") or "unavailable",
            "status": status,
        })
    return logs


init_db()
