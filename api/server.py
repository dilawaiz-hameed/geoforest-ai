"""Single-process multi-port ASGI runner for GeoForest AI.

Binds both ``PORT`` (default 7860, web UI + API) and ``API_PORT`` (default 8000,
loopback/container API) to the exact same FastAPI process so the ML model is
loaded only once in memory while keeping Render, OCI Caddy, and CI/CD smoke
checks 100% compatible.
"""

from __future__ import annotations

import asyncio
import os
import socket

import uvicorn


def _bind_tcp(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    sock.setblocking(False)
    return sock


async def _serve() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    ui_port = int(os.environ.get("PORT", "7860"))
    api_port = int(os.environ.get("API_PORT", str(ui_port)))

    ports = [ui_port]
    if api_port != ui_port:
        ports.append(api_port)

    sockets = [_bind_tcp(host, port) for port in ports]
    config = uvicorn.Config(
        "api.main:app",
        host=host,
        port=ui_port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    try:
        await server.serve(sockets=sockets)
    finally:
        for sock in sockets:
            sock.close()


def main() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
