"""One log format for the apps built on the library (backend, proxy).

Every line is plain text with its own UTC timestamp, level and logger name,
so it reads the same in `docker logs`, `journalctl -o cat`, a dev terminal
or an issue it was pasted into:

    2026-12-15T14:03:12.481Z INFO     app.db.crud  Created interview 42
    2026-12-15T14:03:12.502Z INFO     access  77.66.97.47 "GET /api/me HTTP/1.1" 200 12ms

An app calls `configure_logging()` when its module is imported, which runs
after uvicorn or `fastapi run` has set up its own logging, so this config
wins whichever command started the server. Request lines come from
`AccessLogMiddleware` instead of uvicorn's access log, which has no duration
and cannot leave out health checks.
"""

import logging
import logging.config
import time
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from typing import Any
from urllib.parse import quote

__all__ = ["AccessLogMiddleware", "configure_logging"]

FORMAT = "%(asctime)s %(levelname)-8s %(name)s  %(message)s"

# Libraries that log every request at INFO: an app's own LLM and HTTP calls
# would otherwise outnumber the lines worth reading.
QUIET = ("httpx", "httpcore", "watchfiles")


class UTCFormatter(logging.Formatter):
    """ISO 8601 timestamps in UTC with milliseconds: 2026-12-15T14:03:12.481Z."""

    converter = time.gmtime
    default_time_format = "%Y-%m-%dT%H:%M:%S"
    default_msec_format = "%s.%03dZ"

    def format(self, record: logging.LogRecord) -> str:
        # uvicorn logs everything about the server, "Started server process"
        # included, as `uvicorn.error`, which reads as an error that isn't.
        if record.name == "uvicorn.error":
            record.name = "uvicorn"
        return super().format(record)


def configure_logging(
    level: int | str = logging.INFO, quiet: Iterable[str] = QUIET
) -> None:
    """Send every logger through one stderr handler in the shared format.

    The handler sits on the root logger, so a module's `getLogger(__name__)`
    needs nothing of its own. uvicorn's loggers are pointed there too, and
    its access log is silenced: `AccessLogMiddleware` writes those lines.
    """
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"plain": {"()": UTCFormatter, "format": FORMAT}},
            "handlers": {
                "stderr": {
                    "class": "logging.StreamHandler",
                    "formatter": "plain",
                    "stream": "ext://sys.stderr",
                },
                "null": {"class": "logging.NullHandler"},
            },
            "root": {"level": level, "handlers": ["stderr"]},
            "loggers": {
                "uvicorn": {"handlers": [], "propagate": True},
                "uvicorn.error": {"handlers": [], "propagate": True},
                "uvicorn.access": {"handlers": ["null"], "propagate": False},
                **{name: {"level": logging.WARNING} for name in quiet},
            },
        }
    )


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class AccessLogMiddleware:
    """Log one line per HTTP request: client, request line, status, duration.

    A plain ASGI middleware rather than Starlette's `BaseHTTPMiddleware`, so
    streamed responses pass through untouched; the duration runs until the
    last byte is sent. WebSocket handshakes are left to uvicorn, which logs
    them itself. Requests to `skip_paths` (health checks) are not logged.
    """

    def __init__(self, app: ASGIApp, skip_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.skip_paths = frozenset(skip_paths)
        self.logger = logging.getLogger("access")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.skip_paths:
            await self.app(scope, receive, send)
            return

        # What uvicorn sends when the app raises before it responds.
        status = 500

        async def send_and_record(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        start = time.perf_counter()
        try:
            await self.app(scope, receive, send_and_record)
        finally:
            ms = round((time.perf_counter() - start) * 1000)
            self.logger.info(
                '%s "%s %s HTTP/%s" %d %dms',
                client_host(scope),
                scope["method"],
                request_target(scope),
                scope.get("http_version", "1.1"),
                status,
                ms,
            )


def client_host(scope: Scope) -> str:
    # The client as uvicorn resolved it: behind nginx and with proxy headers
    # trusted, the visitor's address. The port says nothing there, so it is
    # left out.
    client = scope.get("client")
    return client[0] if client else "-"


def request_target(scope: Scope) -> str:
    # As uvicorn's access log renders it. The middleware wraps the whole app,
    # so `path` is the full path, mounts included.
    path = quote(scope["path"])
    query = scope.get("query_string", b"").decode("latin-1")
    return f"{path}?{query}" if query else path
