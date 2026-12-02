from __future__ import annotations

import json
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import alerts, hardware
from .config import ROOT_DIR, settings
from .runtime import runtime


STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "pi_dashboard_session"
_dashboard_session = secrets.token_urlsafe(32)


def authorize(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    session = request.cookies.get(SESSION_COOKIE, "")
    if session and secrets.compare_digest(session, _dashboard_session):
        return

    supplied = None
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not settings.token_matches(supplied):
        raise HTTPException(status_code=401, detail="Invalid viewer token")


@asynccontextmanager
async def lifespan(_: FastAPI):
    hardware.setup()
    runtime.start()
    threading.Thread(target=_publish_online_safely, name="blynk-online", daemon=True).start()
    yield
    runtime.stop()
    hardware.cleanup()


def _publish_online_safely() -> None:
    try:
        alerts.publish_online()
    except Exception as exc:
        safe_error = alerts._safe_detail(f"{type(exc).__name__}: {exc}")
        alerts._set("blynk", "failed", safe_error)
        alerts.logger.error("Blynk online heartbeat failed: %s", safe_error)


app = FastAPI(
    title="Raspberry Pi PMG Fall Detection",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; script-src 'self'; "
        "style-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    )
    return response


@app.get("/", include_in_schema=False)
def dashboard():
    response = FileResponse(STATIC_DIR / "index.html")
    # The LAN dashboard receives an opaque, HttpOnly session. The configured
    # VIEWER_TOKEN stays server-side and never appears in HTML, JS or MJPEG URLs.
    response.set_cookie(
        key=SESSION_COOKIE,
        value=_dashboard_session,
        httponly=True,
        samesite="strict",
        secure=False,  # Raspberry Pi Lite is served over plain HTTP on the LAN.
        path="/",
    )
    return response


@app.get("/healthz")
def health():
    state = runtime.snapshot()["state"]
    code = 503 if state == "fatal_error" else 200
    return JSONResponse({"status": "error" if code == 503 else "ok", "runtime": state}, status_code=code)


@app.get("/api/status", dependencies=[Depends(authorize)])
def status():
    return runtime.snapshot()


@app.get("/api/events", dependencies=[Depends(authorize)])
def events(limit: int = Query(default=20, ge=1, le=100)):
    if not alerts.EVENT_PATH.exists():
        return {"events": []}
    lines = alerts.EVENT_PATH.read_text(encoding="utf-8").splitlines()[-limit:]
    parsed = []
    for line in reversed(lines):
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"events": parsed}


@app.get("/video.mjpg", dependencies=[Depends(authorize)])
def video():
    def frames():
        frame_id = -1
        while True:
            frame_id, jpeg = runtime.wait_for_jpeg(frame_id, timeout=2.0)
            if runtime._stop.is_set():
                return
            if jpeg:
                # Runtime already publishes at WEB_FPS. Sending every newly
                # published frame avoids a second timer that can halve FPS and
                # build visible latency because of millisecond jitter.
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n"
                )

    return StreamingResponse(
        frames(), media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, host=settings.host, port=settings.port,
        log_level="info", access_log=False,
    )
