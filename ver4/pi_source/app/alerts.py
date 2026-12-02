from __future__ import annotations

import json
import logging
import os
import re
import smtplib
import ssl
import threading
from datetime import datetime
from email.message import EmailMessage
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import cv2
import requests

from .config import ROOT_DIR


DATA_DIR = ROOT_DIR / "data"
EVIDENCE_DIR = DATA_DIR / "evidence"
DATA_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)
LOG_PATH = DATA_DIR / "runtime.log"
EVENT_PATH = DATA_DIR / "events.jsonl"

logger = logging.getLogger("fall_pi")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = RotatingFileHandler(LOG_PATH, maxBytes=3_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(threadName)s | %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())

_lock = threading.Lock()
_event_lock = threading.Lock()
_status: dict[str, Any] = {
    "last_fall_at": None,
    "image": {"state": "not_run", "detail": None},
    "telegram": {"state": "not_run", "detail": None},
    "email": {"state": "not_run", "detail": None},
    "blynk": {"state": "not_run", "detail": None},
}


def _safe_detail(detail: object) -> str:
    """Remove configured secrets before a status is logged or sent to the UI."""
    cleaned = str(detail)
    secret_names = (
        "VIEWER_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
        "EMAIL_APP_PASSWORD", "BLYNK_AUTH_TOKEN",
    )
    for name in secret_names:
        secret = os.getenv(name, "").strip()
        if not secret:
            continue
        for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
            cleaned = cleaned.replace(variant, "[REDACTED]")
    return re.sub(r"(?i)(token=)[^&\s]+", r"\1[REDACTED]", cleaned)[:500]


def _set(service: str, state: str, detail: str) -> None:
    with _lock:
        _status[service] = {
            "state": state,
            "detail": _safe_detail(detail),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }


def status() -> dict[str, Any]:
    with _lock:
        return json.loads(json.dumps(_status))


def _location() -> tuple[str, str | None]:
    lat, lon = os.getenv("LOCATION_LAT", "").strip(), os.getenv("LOCATION_LON", "").strip()
    if not lat or not lon:
        return "Location not configured on Raspberry Pi", None
    try:
        latitude, longitude = float(lat), float(lon)
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError("coordinates out of range")
    except ValueError:
        logger.error("Invalid LOCATION_LAT/LOCATION_LON; location omitted")
        return "Location configuration invalid", None
    return f"{latitude:.6f}, {longitude:.6f}", f"https://maps.google.com/?q={latitude},{longitude}"


def _telegram(message: str, image_path: Path) -> str:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return "not configured"
    with image_path.open("rb") as image:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": message},
            files={"photo": image}, timeout=15,
        )
    response.raise_for_status()
    return f"HTTP {response.status_code}"


def _email(message: str, image_path: Path) -> str:
    sender = os.getenv("EMAIL_SENDER", "")
    password = os.getenv("EMAIL_APP_PASSWORD", "")
    receiver = os.getenv("EMAIL_RECEIVER", "")
    if not sender or not password or not receiver:
        return "not configured"
    mail = EmailMessage()
    mail["Subject"], mail["From"], mail["To"] = "[URGENT] Fall detected", sender, receiver
    mail.set_content(message)
    mail.add_attachment(image_path.read_bytes(), maintype="image", subtype="jpeg", filename=image_path.name)
    with smtplib.SMTP(os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "587")), timeout=20) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        smtp.login(sender, password)
        smtp.send_message(mail)
    return "delivered"


def _blynk(confidence: float, location_text: str, maps_url: str | None) -> str:
    token = os.getenv("BLYNK_AUTH_TOKEN", "")
    if not token:
        return "not configured"
    base = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").rstrip("/")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    values = {
        os.getenv("BLYNK_STATUS_PIN", "V0"): f"[{timestamp}] FALL DETECTED",
        os.getenv("BLYNK_CONFIDENCE_PIN", "V1"): f"{confidence * 100:.1f}",
        os.getenv("BLYNK_LOCATION_PIN", "V2"): maps_url or location_text,
    }
    for pin, value in values.items():
        response = requests.get(f"{base}/external/api/update", params={"token": token, pin: value}, timeout=12)
        response.raise_for_status()
    response = requests.get(
        f"{base}/external/api/logEvent",
        params={"token": token, "code": os.getenv("BLYNK_FALL_EVENT_CODE", "fall_detected"),
                "description": f"Fall {confidence * 100:.1f}%. {maps_url or location_text}"[:300]},
        timeout=12,
    )
    response.raise_for_status()
    return "V0/V1/V2 and event delivered"


def publish_online() -> None:
    token = os.getenv("BLYNK_AUTH_TOKEN", "")
    if not token:
        _set("blynk", "skipped", "not configured")
        return
    base = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").rstrip("/")
    pin = os.getenv("BLYNK_STATUS_PIN", "V0")
    response = requests.get(
        f"{base}/external/api/update",
        params={"token": token, pin: f"[{datetime.now():%Y-%m-%d %H:%M:%S}] PI ONLINE"}, timeout=12,
    )
    response.raise_for_status()
    _set("blynk", "success", f"online status sent to {pin}")


def _deliver(frame, confidence: float, diagnostics: dict[str, Any]) -> None:
    now = datetime.now()
    image_path = EVIDENCE_DIR / f"fall_{now:%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(image_path), frame):
        _set("image", "failed", str(image_path))
        return
    _set("image", "success", str(image_path))
    max_evidence = max(10, int(os.getenv("MAX_EVIDENCE_FILES", "200")))
    evidence_files = sorted(
        EVIDENCE_DIR.glob("fall_*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for expired in evidence_files[max_evidence:]:
        try:
            expired.unlink()
        except OSError:
            logger.exception("Could not prune old evidence: %s", expired)
    location_text, maps_url = _location()
    message = (
        f"FALL DETECTED\nTime: {now:%Y-%m-%d %H:%M:%S}\n"
        f"Confidence: {confidence * 100:.1f}%\nLocation: {location_text}"
    )
    if maps_url:
        message += f"\nMap: {maps_url}"
    record = {
        "time": now.isoformat(timespec="seconds"), "confidence": confidence,
        "location": location_text, "map": maps_url, "image": str(image_path), **diagnostics,
    }
    with _event_lock:
        max_log_bytes = max(100_000, int(os.getenv("EVENT_LOG_MAX_BYTES", "5000000")))
        if EVENT_PATH.exists() and EVENT_PATH.stat().st_size >= max_log_bytes:
            archived = EVENT_PATH.with_suffix(".jsonl.1")
            archived.unlink(missing_ok=True)
            EVENT_PATH.replace(archived)
        with EVENT_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.warning("FALL confidence=%.4f image=%s", confidence, image_path)
    for name, call in {
        "telegram": lambda: _telegram(message, image_path),
        "email": lambda: _email(message, image_path),
        "blynk": lambda: _blynk(confidence, location_text, maps_url),
    }.items():
        try:
            detail = call()
            _set(name, "skipped" if detail == "not configured" else "success", detail)
        except Exception as exc:
            safe_error = _safe_detail(f"{type(exc).__name__}: {exc}")
            _set(name, "failed", safe_error)
            logger.error("%s alert failed: %s", name, safe_error)


def dispatch(frame, confidence: float, diagnostics: dict[str, Any]) -> None:
    with _lock:
        _status["last_fall_at"] = datetime.now().isoformat(timespec="seconds")
    threading.Thread(
        target=_deliver, args=(frame.copy(), confidence, diagnostics),
        name="fall-alert", daemon=True,
    ).start()
