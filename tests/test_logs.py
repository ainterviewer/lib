"""The shared log format and the access log the apps write with it."""

import logging

import pytest

from ainterviewer.logs import (
    FORMAT,
    AccessLogMiddleware,
    DropUvicornWebSocketLines,
    UTCFormatter,
    configure_logging,
    format_duration,
    log_columns,
)


def _scope(path="/api/me", query=b"", client=("77.66.97.47", 0), type_="http"):
    return {
        "type": type_,
        "method": "GET",
        "path": path,
        "query_string": query,
        "http_version": "1.1",
        "client": client,
    }


def _app(status=200, error=None):
    async def app(scope, receive, send):
        if error:
            raise error
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    return app


async def _call(middleware, scope):
    sent = []

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        sent.append(message)

    await middleware(scope, receive, send)
    return sent


@pytest.mark.anyio
async def test_a_request_is_logged_with_its_status_and_duration(caplog):
    caplog.set_level(logging.INFO, logger="access")
    sent = await _call(AccessLogMiddleware(_app(404)), _scope(query=b"limit=10"))

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    (record,) = caplog.records
    assert record.name == "access"
    status, ms, method, target, client = record.getMessage().split()
    assert (status, method, target, client) == (
        "404",
        "GET",
        "/api/me?limit=10",
        "77.66.97.47",
    )
    assert ms.endswith("ms")


@pytest.mark.anyio
async def test_a_failed_request_is_logged_as_500(caplog):
    caplog.set_level(logging.INFO, logger="access")
    with pytest.raises(RuntimeError):
        await _call(AccessLogMiddleware(_app(error=RuntimeError())), _scope())

    (record,) = caplog.records
    assert record.getMessage().startswith("500 ")


@pytest.mark.anyio
async def test_health_checks_are_not_logged(caplog):
    caplog.set_level(logging.INFO, logger="access")
    await _call(AccessLogMiddleware(_app(), skip_paths=["/health"]), _scope("/health"))

    assert caplog.records == []


@pytest.mark.anyio
async def test_lifespan_reaches_the_app(caplog):
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    caplog.set_level(logging.INFO, logger="access")

    async def receive():
        return {"type": "lifespan.startup"}

    async def send(message):
        pass

    await AccessLogMiddleware(app)({"type": "lifespan"}, receive, send)

    assert seen == ["lifespan"]
    assert caplog.records == []


def _ws_app(*steps):
    """A WebSocket app that sends or receives each of `steps` in turn."""

    async def app(scope, receive, send):
        for step in steps:
            if isinstance(step, BaseException):
                raise step
            if step == "receive":
                await receive()
            else:
                await send(step)

    return app


async def _ws_call(app, incoming=({"type": "websocket.connect"},)):
    pending = list(incoming)

    async def receive():
        return pending.pop(0)

    async def send(message):
        pass

    await AccessLogMiddleware(app)(_scope("/ws/ai", type_="websocket"), receive, send)


def _lines(caplog):
    return [" ".join(r.getMessage().split()) for r in caplog.records]


ACCEPT = {"type": "websocket.accept"}


@pytest.mark.anyio
async def test_a_websocket_is_logged_when_it_opens_and_when_it_closes(caplog):
    caplog.set_level(logging.INFO, logger="access")
    app = _ws_app("receive", ACCEPT, "receive")
    incoming = [
        {"type": "websocket.connect"},
        {"type": "websocket.disconnect", "code": 1001},
    ]
    await _ws_call(app, incoming)

    opened, closed = _lines(caplog)
    assert opened == "101 - WS /ws/ai 77.66.97.47"
    assert closed.startswith("101 ") and closed.endswith(
        " WS /ws/ai 77.66.97.47 closed 1001"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("steps", "line"),
    [
        (["receive", {"type": "websocket.close", "code": 1008}], "403"),
        (["receive", {"type": "websocket.http.response.start", "status": 401}], "401"),
        (["receive"], "403"),
    ],
    ids=["closed-before-accept", "denial-response", "returned-without-accepting"],
)
async def test_a_refused_handshake_is_one_line_with_the_clients_status(
    caplog, steps, line
):
    caplog.set_level(logging.INFO, logger="access")
    await _ws_call(_ws_app(*steps))

    (only,) = _lines(caplog)
    assert only.startswith(f"{line} ") and only.endswith(" WS /ws/ai 77.66.97.47")


@pytest.mark.anyio
async def test_a_websocket_whose_app_fails_closes_with_1011(caplog):
    caplog.set_level(logging.INFO, logger="access")
    with pytest.raises(RuntimeError):
        await _ws_call(_ws_app("receive", ACCEPT, RuntimeError()))

    assert _lines(caplog)[-1].endswith(" closed 1011")


@pytest.mark.parametrize(
    ("ms", "text"),
    [
        (None, "     -"),
        (12, "  12ms"),
        (999, " 999ms"),
        (1250, " 1.25s"),
        (9994, " 9.99s"),
        (9995, " 10.0s"),
        (58_481, " 58.5s"),
        (59_950, " 1m00s"),
        (2_112_000, "35m12s"),
        (3_900_000, " 1h05m"),
    ],
)
def test_durations_take_six_columns(ms, text):
    assert format_duration(ms) == text


def test_uvicorns_websocket_lines_are_dropped():
    keep = DropUvicornWebSocketLines().filter

    assert not keep(_record(name="uvicorn.error", msg='%s - "WebSocket %s" [accepted]'))
    assert not keep(_record(name="uvicorn.error", msg="connection open"))
    assert keep(_record(name="uvicorn.error", msg="Started server process [%d]"))


def test_timestamps_are_utc_with_milliseconds():
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "hi", None, None)
    record.created = 0.25
    record.msecs = 250

    assert UTCFormatter("%(asctime)s").format(record) == "1970-01-01T00:00:00.250Z"


def test_module_loggers_and_uvicorn_share_the_root_handler():
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging()

        assert [type(h.formatter) for h in root.handlers] == [UTCFormatter]
        assert root.level == logging.INFO
        assert logging.getLogger("uvicorn.error").propagate
        assert not logging.getLogger("uvicorn.access").propagate
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        root.handlers[:], root.level = saved[0], saved[1]


def _record(name="app.db.crud", level=logging.INFO, msg="hi", args=None, **extra):
    record = logging.LogRecord(name, level, __file__, 1, msg, args, None)
    record.__dict__.update(extra)
    return record


def test_lines_are_plain_without_colors():
    line = UTCFormatter("%(levelname)-8s %(name)s  %(message)s").format(_record())

    assert line == "INFO     app.db.crud  hi"


def test_colors_mark_level_and_name_but_keep_the_columns():
    formatter = UTCFormatter("%(levelname)-8s %(name)s  %(message)s", use_colors=True)
    record = _record(level=logging.WARNING)
    line = formatter.format(record)

    assert line == "\033[33mWARNING \033[0m \033[35mapp.db.crud\033[0m  hi"
    # The record other handlers see is left as it came.
    assert (record.levelname, record.name) == ("WARNING", "app.db.crud")


def _columns(caplog, *args, **kwargs):
    caplog.set_level(logging.INFO, logger="columns")
    log_columns(logging.getLogger("columns"), *args, **kwargs)
    return caplog.records[-1]


def test_colors_mark_a_lines_status_and_slow_duration(caplog):
    record = _columns(caplog, 503, 6090, "GET", "/x 1.2.3.4")

    assert UTCFormatter("%(message)s", use_colors=True).format(record) == (
        "\033[1;31m503\033[0m \033[1;31m 6.09s\033[0m GET      /x 1.2.3.4"
    )


def test_a_browsers_close_without_a_code_is_no_alarm(caplog):
    record = _columns(
        caplog, 101, 2000, "WS", "/ws/ai 1.2.3.4", slow=None, close_code=1005
    )

    assert (
        UTCFormatter("%(message)s", use_colors=True)
        .format(record)
        .endswith("\033[2mclosed 1005\033[0m")
    )


def test_lines_without_a_status_keep_the_columns(caplog):
    plain = UTCFormatter(FORMAT.replace("%(asctime)s ", ""))
    access = plain.format(_columns(caplog, 200, 26, "GET", "/api/me 1.2.3.4"))
    turn = plain.format(
        _columns(
            caplog, None, 3150, "question", "interview c4d653ff", slow=(5000, 15000)
        )
    )

    # The duration ends, and the kind starts, in the same column.
    assert access.index("26ms") + len("26ms") == turn.index("3.15s") + len("3.15s")
    assert access.index("GET") == turn.index("question")
    assert turn.split() == [
        "INFO",
        "columns",
        "3.15s",
        "question",
        "interview",
        "c4d653ff",
    ]


def test_short_logger_names_line_up():
    plain = UTCFormatter(FORMAT.replace("%(asctime)s ", ""))

    assert plain.format(_record(name="turn")) == "INFO     turn     hi"
    assert plain.format(_record(name="uvicorn")) == "INFO     uvicorn  hi"


def test_interview_text_stays_out_of_the_logs_at_debug(caplog):
    from ainterviewer.agents.base import content_logger

    # The root at DEBUG, as someone chasing a bug on a server might set it.
    caplog.set_level(logging.DEBUG)
    content_logger.debug("classifying text: %s", "my salary is 41,000")
    logging.getLogger("ainterviewer.agents").debug("Master selecting probe strategy")

    assert "salary" not in caplog.text
    assert "Master selecting probe strategy" in caplog.text
