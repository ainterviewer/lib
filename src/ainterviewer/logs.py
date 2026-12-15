"""One log format for the apps built on the library (backend, proxy).

Every line is plain text with its own UTC timestamp, level and logger name,
so it reads the same in `docker logs`, `journalctl -o cat`, a dev terminal
or an issue it was pasted into:

    2026-12-15T14:03:12.481Z INFO     app.db.crud  Created interview 42
    2026-12-15T14:03:12.502Z INFO     access  200    12ms GET     /api/me 77.66.97.47

In a terminal (a dev server, not `docker logs` or journald) the level,
logger name and a request's status and duration are colored, unless
NO_COLOR is set.

An app calls `configure_logging()` when its module is imported, which runs
after uvicorn or `fastapi run` has set up its own logging, so this config
wins whichever command started the server. Request lines come from
`AccessLogMiddleware` instead of uvicorn's access log, which has no duration
and cannot leave out health checks.
"""

import logging
import logging.config
import os
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from typing import Any
from urllib.parse import quote

__all__ = ["AccessLogMiddleware", "configure_logging"]

FORMAT = "%(asctime)s %(levelname)-8s %(name)s  %(message)s"

# Libraries that log every request at INFO: an app's own LLM and HTTP calls
# would otherwise outnumber the lines worth reading.
QUIET = ("httpx", "httpcore", "watchfiles")


RESET = "\033[0m"
DIM = "\033[2m"
LEVEL_COLORS = {
    "DEBUG": DIM,
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[1;31m",
    "CRITICAL": "\033[1;31m",
}
STATUS_COLORS = {"2": "\033[32m", "3": "\033[36m", "4": "\033[33m", "5": "\033[1;31m"}
NAME_COLOR = "\033[35m"


class UTCFormatter(logging.Formatter):
    """ISO 8601 timestamps in UTC with milliseconds: 2026-12-15T14:03:12.481Z.

    With `use_colors`, the timestamp is dimmed, the level and logger name
    colored, and an access line's status colored by class and its duration
    when slow. The record itself is left as it came.
    """

    converter = time.gmtime
    default_time_format = "%Y-%m-%dT%H:%M:%S"
    default_msec_format = "%s.%03dZ"

    def __init__(self, fmt: str | None = None, *, use_colors: bool = False) -> None:
        super().__init__(fmt)
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        # uvicorn logs everything about the server, "Started server process"
        # included, as `uvicorn.error`, which reads as an error that isn't.
        if record.name == "uvicorn.error":
            record.name = "uvicorn"
        if not self.use_colors:
            return super().format(record)

        record = logging.makeLogRecord(record.__dict__)
        color = LEVEL_COLORS.get(record.levelname, "")
        # Padded before coloring: the codes would count towards the width.
        record.levelname = f"{color}{record.levelname:<8}{RESET}"
        record.name = f"{NAME_COLOR}{record.name}{RESET}"
        status = getattr(record, "status", None)
        if status is not None:
            record.msg, record.args = colored_access(record, status), None
        return super().format(record)

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        stamp = super().formatTime(record, datefmt)
        return f"{DIM}{stamp}{RESET}" if self.use_colors else stamp


def colored_access(record: logging.LogRecord, status: int) -> str:
    """An access line with its status colored by class and a slow duration."""
    ms: int = getattr(record, "duration_ms", 0)
    message = record.getMessage()
    head = f"{status} {ms:>5}ms"
    if not message.startswith(head):
        return message
    # Dim while fast; a second or more turns yellow, five seconds red.
    slow = "\033[1;31m" if ms >= 5000 else "\033[33m" if ms >= 1000 else DIM
    return (
        f"{STATUS_COLORS.get(str(status)[0], '')}{status}{RESET} "
        f"{slow}{ms:>5}ms{RESET}{message[len(head) :]}"
    )


def use_colors() -> bool:
    """Whether stderr is a terminal and NO_COLOR (no-color.org) is unset."""
    return sys.stderr.isatty() and not os.environ.get("NO_COLOR")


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
            "formatters": {
                "plain": {"()": UTCFormatter, "fmt": FORMAT, "use_colors": use_colors()}
            },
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
    """Log one line per HTTP request: status, duration, method, path, client.

    The fixed-width fields come first, so status, duration, method and path
    each start in the same column on every line; the client, as wide as its
    address, comes last. The HTTP version is left out: it is 1.1 throughout.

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
                # Padded for OPTIONS, the longest method, and a duration of
                # up to 99 seconds.
                "%d %5dms %-7s %s %s",
                status,
                ms,
                scope["method"],
                request_target(scope),
                client_host(scope),
                # For the formatter's colors, which would otherwise have to
                # parse them back out of the message.
                extra={"status": status, "duration_ms": ms},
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
