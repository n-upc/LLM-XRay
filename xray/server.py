import argparse
import asyncio
import ipaddress
import json
import logging
import re
import threading
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from .checkpoint import REVISION, ROOT
from .reference import configure_cpu

LOG = logging.getLogger("llm-xray")
DIST = ROOT / "web" / "dist"
IPv4Mode = Literal["localhost", "lan"]


class Target(BaseModel):
    kind: IPv4Mode = "localhost"
    host: str = Field(default="", max_length=45)
    port: int = Field(default=8765, ge=1, le=65535)
    key: SecretStr = Field(default_factory=lambda: SecretStr(""), max_length=256)


class Start(BaseModel):
    mode: Literal["local", "localhost", "lan", "compare"]
    prompt: str = Field(min_length=1, max_length=2500)
    tokens: int = Field(ge=1, le=128)
    delay: int = Field(ge=0, le=500, default=0)
    inspect: int | None = Field(ge=0, le=29, default=None)
    target: Target = Field(default_factory=Target)


class Controls(BaseModel):
    delay: int = Field(ge=0, le=500)
    inspect: int | None = Field(ge=0, le=29, default=None)


def build_app(threads):
    from .inference import identity
    from .remote import Endpoint, LocalWorker, Remote
    from .session import TRACES, Engine, Run, describe_error, trace_csv
    from .wire import ProtocolError
    from .worker import key_bytes

    def endpoint(target):
        if target.kind == "localhost":
            if local.endpoint is None:
                raise HTTPException(503, local.error or "El proceso B todavía está cargando el modelo.")
            if local.process.poll() is not None:
                raise HTTPException(503, "El proceso B está detenido. Para volver a iniciarlo, reinicia LLM X-Ray.")
            return local.endpoint
        try:
            ip = ipaddress.IPv4Address(target.host.strip())
            if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip == ipaddress.IPv4Address("255.255.255.255"):
                raise ValueError("Introduce la IPv4 de la interfaz del nodo B.")
            return Endpoint(str(ip), target.port, key_bytes(target.key.get_secret_value()))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @asynccontextmanager
    async def lifespan(_app):
        def wait_local():
            try:
                local.wait()
            except RuntimeError as exc:
                LOG.error("%s", exc)

        threading.Thread(target=wait_local, daemon=True).start()
        try:
            yield
        finally:
            local.close()

    engine, local = Engine(), LocalWorker(threads)
    runs = {}
    guard = threading.Lock()
    app = FastAPI(title="LLM X-Ray", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def permitted(headers):
        host = headers.get("host", "")
        host_ok = re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", host) is not None
        origin = headers.get("origin")
        return host_ok and (origin is None or origin == f"http://{host}")

    @app.middleware("http")
    async def verify_browser(request: Request, call_next):
        if not permitted(request.headers):
            return JSONResponse({"detail": "Se requiere un origen HTTP local."}, status_code=403)
        return await call_next(request)

    @app.get("/api/system")
    def system():
        return {"node": identity("A"), "revision": REVISION,
                "local_worker": "stopped" if local.process.poll() is not None else
                ("ready" if local.endpoint else "loading")}

    @app.post("/api/probe")
    def probe(target: Target):
        address = endpoint(target)
        try:
            with Remote(address) as worker:
                return {"host": address.host, "port": address.port, **worker.ping()}
        except (OSError, EOFError, ProtocolError) as exc:
            raise HTTPException(503, describe_error(exc)) from exc

    @app.post("/api/worker/stop")
    def stop_worker(target: Target):
        with guard:
            active = next((run for run in runs.values() if run.status == "running"), None)
            address = active.endpoint if active and active.endpoint else endpoint(target)
        try:
            with Remote(address) as worker:
                worker.stop()
        except (OSError, EOFError, ProtocolError) as exc:
            raise HTTPException(503, describe_error(exc)) from exc
        return {"message": "El proceso B ha aceptado la orden de detenerse."}

    @app.post("/api/runs", status_code=202)
    def start(body: Start):
        prompt = body.prompt.strip()
        if not prompt:
            raise HTTPException(422, "Introduce un prompt.")
        distinguished = body.target.kind if body.mode == "compare" else body.mode
        address = endpoint(body.target.model_copy(update={"kind": distinguished})) if distinguished != "local" else None
        with guard:
            if any(run.status == "running" for run in runs.values()):
                raise HTTPException(409, "Ya hay una inferencia en ejecución.")
            run = Run(body.mode, prompt, body.tokens, body.delay, body.inspect, address)
            runs[run.id] = run
            while len(runs) > 12:
                del runs[next(iter(runs))]
        threading.Thread(target=engine.execute, args=(run, distinguished), daemon=True).start()
        return run.metadata()

    @app.patch("/api/runs/{run_id}/controls")
    def controls(run_id: str, body: Controls):
        run = runs.get(run_id)
        if run is None:
            raise HTTPException(404, "Ejecución desconocida.")
        with run.lock:
            run.delay, run.inspect = body.delay, body.inspect
        return body

    @app.websocket("/api/ws/{run_id}")
    async def websocket(socket: WebSocket, run_id: str, offset: int = 0):
        run = runs.get(run_id)
        if run is None or not permitted(socket.headers) or offset < 0:
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            while True:
                events, state = run.batch(offset)
                if events:
                    await socket.send_json(events)
                    offset += len(events)
                if state != "running":
                    await socket.close()
                    return
                await asyncio.sleep(.02)
        except (WebSocketDisconnect, RuntimeError):
            pass

    def load_trace(trace_id):
        if not re.fullmatch(r"[a-f0-9]{32}", trace_id):
            raise HTTPException(404, "Traza desconocida.")
        run = runs.get(trace_id)
        if run and run.status != "running":
            events, _ = run.batch(0)
            return {**run.metadata(), "events": events}
        try:
            return json.loads((TRACES / f"{trace_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(404, "Traza desconocida o todavía en curso.") from exc

    @app.get("/api/traces")
    def traces():
        files = sorted(TRACES.glob("*.json"), key=lambda file: file.stat().st_mtime, reverse=True)
        listing = []
        for file in files[:60]:
            if re.fullmatch(r"[a-f0-9]{32}", file.stem):
                try:
                    trace = load_trace(file.stem)
                except HTTPException:
                    continue
                listing.append({k: trace[k] for k in ("id", "created", "mode", "prompt", "status")})
        return listing

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str, format: Literal["json", "csv"] = "json", download: bool = False):
        recorded = load_trace(trace_id)
        headers = {"Content-Disposition": f'attachment; filename="xray-{trace_id}.{format}"'} if download else None
        if format == "csv":
            return Response(trace_csv(recorded), media_type="text/csv", headers=headers)
        return JSONResponse(recorded, headers=headers)

    if (DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        if not (DIST / "index.html").is_file():
            raise HTTPException(503, "Compila la interfaz con npm --prefix web run build.")
        return FileResponse(DIST / "index.html")

    @app.get("/xray.svg")
    def icon():
        return FileResponse(DIST / "xray.svg")

    return app


def main():
    parser = argparse.ArgumentParser(description="LLM X-Ray, interfaz y coordinador A")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.threads <= 64:
        parser.error("Puerto o hilos fuera de rango.")
    configure_cpu(args.threads)
    uvicorn.run(build_app(args.threads), host="127.0.0.1", port=args.port,
                ws="websockets-sansio", ws_max_size=131_072, access_log=False)


if __name__ == "__main__":
    main()
