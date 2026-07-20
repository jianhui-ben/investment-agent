"""Shared fixtures. The no-network guard is autouse: every test in this suite
proves the pipeline makes zero external calls (Phase 1 sandbox contract)."""

import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise RuntimeError("Network access is blocked in tests (sandbox contract)")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
