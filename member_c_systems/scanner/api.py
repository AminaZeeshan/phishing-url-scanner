"""Local web API. Listens on this computer only and never contacts another server."""
from collections import OrderedDict
import secrets
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import csv_io, sidecar
from .engine import DEFAULT_MODEL, Scanner
from .teammates import MEMBER_C_DIR

STATIC_DIR = MEMBER_C_DIR / "static"
MAX_EXPORTS = 5
MAX_SCAN_BODY = 256 * 1024
ModelName = Literal["mlp_v1", "logreg_v1"]


class ScanRequest(BaseModel):
    url: str
    model: ModelName = DEFAULT_MODEL
    explain: bool = True


def create_app(scanner: Scanner | None = None, playbook="load") -> FastAPI:
    # The built-in /docs page loads scripts from the internet, so it is switched off.
    app = FastAPI(title="Offline URL Scanner", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    scanner = scanner or Scanner()
    app.state.playbook = sidecar.load_playbook() if playbook == "load" else playbook
    exports: OrderedDict[str, str] = OrderedDict()

    @app.middleware("http")
    async def protect(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if request.url.path == "/api/scan" and length.isdigit() and int(length) > MAX_SCAN_BODY:
            return JSONResponse({"detail": "The link is too long to check."}, 413)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        return {"status": "ok", "models": list(scanner.models), "default_model": DEFAULT_MODEL,
                "thresholds": scanner.thresholds,
                "playbook": "ok" if app.state.playbook else "unavailable"}

    @app.post("/api/scan")
    def scan(body: ScanRequest):
        if not body.url.strip():
            raise HTTPException(400, "Paste a link first.")
        verdict = scanner.scan(body.url, body.model)          # 1. score, frozen
        explanation = sidecar.explain_safely(verdict, app.state.playbook, body.explain)  # 2. notes
        return {"verdict": verdict.to_dict(), "thresholds": scanner.thresholds[body.model],
                "explanation": explanation}

    @app.post("/api/batch")
    async def batch(request: Request, model: ModelName = DEFAULT_MODEL, column: str | None = None):
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > csv_io.MAX_BYTES:
                break
        try:
            urls, used = csv_io.read_urls(bytes(data), column)
        except csv_io.CsvProblem as problem:
            return JSONResponse({"detail": str(problem), "columns": problem.columns}, 400)
        report = csv_io.audit(scanner, urls, model)
        export_id = secrets.token_urlsafe(12)
        exports[export_id] = csv_io.export_csv(report["ranked"])
        while len(exports) > MAX_EXPORTS:
            exports.popitem(last=False)
        return {"column": used, "model": model, "total": report["total"],
                "counts": report["counts"], "top_domains": report["top_domains"],
                "export_id": export_id,
                "rows": [{"row": n, "url": v.url, "risk_tier": v.risk_tier, "score": v.score,
                          "reason": v.reason} for n, v in report["ranked"]]}

    @app.get("/api/export/{export_id}")
    def export(export_id: str):
        if export_id not in exports:
            raise HTTPException(404, "This result is no longer kept. Upload the file again.")
        return Response(exports[export_id].encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="scan_results.csv"'})

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
