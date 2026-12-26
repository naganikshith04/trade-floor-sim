import os
import socket
from types import SimpleNamespace

import pytest
from hypothesis import settings

settings.register_profile("ci", derandomize=True, deadline=None, max_examples=60)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


class NetworkBlocked(RuntimeError):
    pass


def _blocked(*args, **kwargs):
    raise NetworkBlocked("network access is blocked in tests")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


class FakeClient:
    """Stands in for ollama.Client. `script` items are reply strings or exceptions."""

    def __init__(self, script=None, default='{"nope"', models=("qwen3.5:9b",), context=4096):
        self.script = list(script or [])
        self.default = default
        self.calls = []
        self.models = models
        self.context = context

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(
            message=SimpleNamespace(content=item), eval_count=7, done_reason="stop"
        )

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m, digest="abc") for m in self.models])

    def ps(self):
        return SimpleNamespace(
            models=[SimpleNamespace(model=m, context_length=self.context) for m in self.models]
        )
