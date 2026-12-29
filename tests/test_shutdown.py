"""Server shutdown must not crash on a websocket the browser has already closed (Restart button)."""

from types import SimpleNamespace

import pytest

wsproto_impl = pytest.importorskip("uvicorn.protocols.websockets.wsproto_impl")
from wsproto.utilities import LocalProtocolError  # noqa: E402

from gpplus_gui import app  # noqa: E402


class _ClosedConn:
    def send(self, event):
        raise LocalProtocolError(f"Event {event} cannot be sent in state ConnectionState.CLOSED.")


def _closed_protocol():
    closed = []
    proto = SimpleNamespace(
        stop_keepalive=lambda: None, close_sent=False, close_timer=None,
        handshake_complete=True, response_started=False,
        queue=SimpleNamespace(put_nowait=lambda msg: None), conn=_ClosedConn(),
        transport=SimpleNamespace(close=lambda: closed.append(True), write=lambda data: None),
    )
    return proto, closed


def test_shutdown_tolerates_closed_websocket():
    app._tolerate_closed_websockets()
    app._tolerate_closed_websockets()  # idempotent: a restart in the same process must not wrap twice
    proto, closed = _closed_protocol()
    wsproto_impl.WSProtocol.shutdown(proto)  # raised LocalProtocolError before the fix
    assert closed == [True]
