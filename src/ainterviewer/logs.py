"""One log format for the apps built on the library (backend, proxy).

Every line is plain text with its own UTC timestamp, level and logger name,
so it reads the same in `docker logs`, `journalctl -o cat`, a dev terminal
or an issue it was pasted into:

    2026-12-15T14:03:12.481Z INFO     app.db.crud  Created interview 42
    2026-12-15T14:03:12.502Z INFO     access  200   12ms GET     /api/me 77.66.97.47
    2026-12-15T14:03:13.020Z INFO     access  101      - WS      /ws/ai 77.66.97.47
    2026-12-15T14:38:25.311Z INFO     access  101 35m12s WS      /ws/ai 77.66.97.47 closed 1001

In a terminal (a dev server, not `docker logs` or journald) the level,
logger name and a request's status and duration are colored, unless
NO_COLOR is set.

An app calls `configure_logging()` when its module is imported, which runs
after uvicorn or `fastapi run` has set up its own logging, so this config
wins whichever command started the server. Request lines come from
`AccessLogMiddleware` instead of uvicorn's access log, which has no duration
and cannot leave out health checks. It logs a WebSocket when it opens and
again when it closes, with its lifetime and close code, in place of
uvicorn's handshake and "connection open/closed" lines, which say neither.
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
# 1xx is a WebSocket opening (101), cyan like a redirect: neither is an outcome.
STATUS_COLORS = {
    "1": "\033[36m",
    "2": "\033[32m",
    "3": "\033[36m",
    "4": "\033[33m",
    "5": "\033[1;31m",
}
NAME_COLOR = "\033[35m"


# What an interview's agents send the model and get back: prompts with the
# conversation so far, and the probes and classifications written from it.
# That is research data, so it is off whatever the root level, DEBUG
# included, and on only where AINTERVIEWER_LOG_CONTENT=1 asks for it, as in
# a dev shell working on prompts. Never set it on a server.
content_logger = logging.getLogger("ainterviewer.content")
content_logger.setLevel(
    logging.DEBUG
    if os.environ.get("AINTERVIEWER_LOG_CONTENT") == "1"
    else logging.WARNING
)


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
    """An access line with its status colored by class, a slow request's
    duration, and a WebSocket's close code unless it closed normally."""
    ms: int | None = getattr(record, "duration_ms", None)
    code: int | None = getattr(record, "close_code", None)
    message = record.getMessage()
    head = f"{status} {format_duration(ms)}"
    if not message.startswith(head):
        return message
    body = message[len(head) :]

    # A request is dim while fast, yellow from a second, red from five. A
    # WebSocket lives for minutes by design, so its lifetime stays dim.
    if ms is None or ms < 1000 or getattr(record, "websocket", False):
        slow = DIM
    else:
        slow = "\033[1;31m" if ms >= 5000 else "\033[33m"
    tail = f" closed {code}"
    if code is not None and body.endswith(tail):
        # 1000 and 1001 are a normal close and a client going away; 1011 is
        # the app failing, anything else a dropped or refused connection.
        color = (
            DIM
            if code in (1000, 1001)
            else STATUS_COLORS["5"]
            if code == 1011
            else "\033[33m"
        )
        body = f"{body[: -len(tail)]} {color}closed {code}{RESET}"
    return (
        f"{STATUS_COLORS.get(str(status)[0], '')}{status}{RESET} "
        f"{slow}{format_duration(ms)}{RESET}{body}"
    )


def format_duration(ms: int | None) -> str:
    """Six columns, about three significant digits: `  12ms`, ` 1.25s`,
    ` 58.5s`, `35m12s`, ` 1h05m`; `     -` for none yet.

    The unit grows with the value, as Go prints a duration, so a number
    never needs its digits counted.
    """
    # Each bound is where the next format would round up to the one after:
    # 9995ms would print as 10.00s, 59950ms as 60.0s.
    if ms is None:
        text = "-"
    elif ms < 1000:
        text = f"{ms}ms"
    elif ms < 9995:
        text = f"{ms / 1000:.2f}s"
    elif ms < 59_950:
        text = f"{ms / 1000:.1f}s"
    elif ms < 3_600_000:
        minutes, seconds = divmod(round(ms / 1000), 60)
        text = f"{minutes}m{seconds:02d}s"
    else:
        hours, minutes = divmod(ms // 60_000, 60)
        text = f"{hours}h{minutes:02d}m"
    return f"{text:>6}"


class DropUvicornWebSocketLines(logging.Filter):
    """Drop uvicorn's WebSocket lines, which `AccessLogMiddleware` replaces.

    Matched on uvicorn's message templates, the same in all three of its
    WebSocket implementations: the handshake (`"WebSocket /ws/ai"
    [accepted]`, or a refusal's status) and the "connection open" and
    "connection closed" the `websockets` package logs on uvicorn's logger,
    which name no connection.
    """

    TEMPLATES = frozenset(
        {
            '%s - "WebSocket %s" [accepted]',
            '%s - "WebSocket %s" 403',
            '%s - "WebSocket %s" %d',
            "connection open",
            "connection closed",
        }
    )

    def filter(self, record: logging.LogRecord) -> bool:
        return record.msg not in self.TEMPLATES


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
            "filters": {"websockets": {"()": DropUvicornWebSocketLines}},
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
                "uvicorn.error": {
                    "handlers": [],
                    "propagate": True,
                    "filters": ["websockets"],
                },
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
    """Log HTTP requests and WebSockets: status, duration, method, path, client.

    The fixed-width fields come first, so status, duration, method and path
    each start in the same column on every line; the client, as wide as its
    address, comes last. The HTTP version is left out: it is 1.1 throughout.

    An HTTP request is one line once its response is sent. A WebSocket is
    two, both with status 101 and method `WS`: one when the app accepts it,
    so a live connection shows, and one when it closes, with its lifetime
    and close code. A handshake the app turns down is one line with the
    status the client got.

    A plain ASGI middleware rather than Starlette's `BaseHTTPMiddleware`, so
    streamed responses pass through untouched; the duration runs until the
    last byte is sent. Requests to `skip_paths` (health checks) are not
    logged.
    """

    def __init__(self, app: ASGIApp, skip_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.skip_paths = frozenset(skip_paths)
        self.logger = logging.getLogger("access")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The type first: a lifespan scope has no path, and a KeyError here
        # would pass for an app without lifespan support, which uvicorn then
        # starts without running its startup.
        if (
            scope["type"] not in ("http", "websocket")
            or scope["path"] in self.skip_paths
        ):
            await self.app(scope, receive, send)
        elif scope["type"] == "http":
            await self.http(scope, receive, send)
        else:
            await self.websocket(scope, receive, send)

    async def http(self, scope: Scope, receive: Receive, send: Send) -> None:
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
            self.log(scope, status, elapsed_ms(start), scope["method"])

    async def websocket(self, scope: Scope, receive: Receive, send: Send) -> None:
        accepted = False
        # The status a refused handshake got, and the code an accepted
        # connection closed with, from whichever side closed it first.
        refused: int | None = None
        close_code: int | None = None

        async def send_and_record(message: Message) -> None:
            nonlocal accepted, refused, close_code
            if message["type"] == "websocket.accept":
                accepted = True
                self.log(scope, 101, None, "WS")
            elif message["type"] == "websocket.close":
                if accepted:
                    close_code = close_code or message.get("code", 1000)
                else:
                    # uvicorn answers a close before the accept with a 403.
                    refused = 403
            elif message["type"] == "websocket.http.response.start":
                refused = message["status"]
            await send(message)

        async def receive_and_record() -> Message:
            nonlocal close_code
            message = await receive()
            if message["type"] == "websocket.disconnect":
                # 1005 is the code for a close frame that carried none.
                close_code = close_code or message.get("code", 1005)
            return message

        start = time.perf_counter()
        try:
            await self.app(scope, receive_and_record, send_and_record)
        except Exception:
            # What uvicorn answers or closes with when the app raises.
            if accepted:
                close_code = close_code or 1011
            else:
                refused = refused or 500
            raise
        finally:
            ms = elapsed_ms(start)
            if accepted:
                # An app that returns without closing is closed with a 1000.
                self.log(scope, 101, ms, "WS", close_code or 1000)
            else:
                # Returning without accepting gets the client a 403 too.
                self.log(scope, refused or 403, ms, "WS")

    def log(
        self,
        scope: Scope,
        status: int,
        ms: int | None,
        method: str,
        close_code: int | None = None,
    ) -> None:
        message = "%d %s %-7s %s %s"
        args: tuple[object, ...] = (
            status,
            format_duration(ms),
            # Padded for OPTIONS, the longest method.
            method,
            request_target(scope),
            client_host(scope),
        )
        if close_code is not None:
            message += " closed %d"
            args += (close_code,)
        self.logger.info(
            message,
            *args,
            # For the formatter's colors, which would otherwise have to parse
            # them back out of the message.
            extra={
                "status": status,
                "duration_ms": ms,
                "close_code": close_code,
                "websocket": method == "WS",
            },
        )


def elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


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
