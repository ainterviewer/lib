"""The shared log format and the access log the apps write with it."""

import logging

import pytest

from ainterviewer.logs import AccessLogMiddleware, UTCFormatter, configure_logging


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
@pytest.mark.parametrize("scope", [_scope(path="/health"), _scope(type_="websocket")])
async def test_health_checks_and_websockets_are_not_logged(caplog, scope):
    caplog.set_level(logging.INFO, logger="access")
    await _call(AccessLogMiddleware(_app(), skip_paths=["/health"]), scope)

    assert caplog.records == []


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


def test_colors_mark_an_access_lines_status_and_slow_duration():
    formatter = UTCFormatter("%(message)s", use_colors=True)
    record = _record(
        name="access",
        msg="%d %5dms %-7s %s %s",
        args=(503, 6090, "GET", "/x", "1.2.3.4"),
        status=503,
        duration_ms=6090,
    )

    assert formatter.format(record) == (
        "\033[1;31m503\033[0m \033[1;31m 6090ms\033[0m GET     /x 1.2.3.4"
    )
