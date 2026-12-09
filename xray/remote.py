import json
import os
import queue
import secrets
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from time import perf_counter

from .checkpoint import REVISION, ROOT
from .inference import CUT, VOCABULARY, from_wire, identity, to_wire
from .wire import ProtocolError, connect
from .worker import KEY_ENV


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    key: bytes = field(repr=False)


class Remote:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.context = None

    def __enter__(self):
        endpoint = self.endpoint
        self.context = connect(endpoint.host, endpoint.port, endpoint.key, identity("A"))
        self.channel, self.node = self.context.__enter__()
        if self.node.get("revision") != REVISION or self.node.get("role") != "B":
            self.__exit__(None, None, None)
            raise ProtocolError("Identidad o revisión del worker incompatible.")
        self.channel.sock.settimeout(8)
        return self

    def __exit__(self, *exc):
        return self.context.__exit__(*exc)

    def _expect(self, kind):
        msg, data = self.channel.receive()
        if msg["kind"] == "error":
            raise ProtocolError(str(msg["message"]))
        if msg["kind"] != kind:
            raise ProtocolError(f"Se esperaba {kind}; recibido {msg['kind']}.")
        return msg, data

    def ping(self):
        timestamp = perf_counter()
        self.channel.send({"kind": "ping"})
        msg, _ = self._expect("pong")
        return {"rtt_ms": (perf_counter() - timestamp) * 1000, "node": self.node, **msg["resources"]}

    def stop(self):
        self.channel.send({"kind": "stop"})
        self._expect("stopping")

    def begin(self, *, validate=False):
        self.channel.send({"kind": "begin", "validate": validate})
        self._expect("begun")

    def end(self):
        self.channel.send({"kind": "end"})
        self._expect("ended")

    def step(self, hidden, position, inspect, emit=None, *, validate=False, sent=None):
        channel = self.channel
        sent_before, received_before = channel.sent, channel.received
        raw = to_wire(hidden)
        start = perf_counter()
        channel.send({"kind": "step", "position": position, "count": hidden.shape[1],
                      "inspect": inspect if inspect is not None and inspect >= CUT else None}, raw)
        if sent:
            sent(channel.sent - sent_before)
        for _ in range(34):
            msg, payload = channel.receive()
            kind = msg.pop("kind")
            if kind == "event" and emit is not None and not payload:
                emit(msg.pop("event"), **msg)
                continue
            if kind != "result":
                raise ProtocolError("Respuesta inesperada al paso de inferencia.")
            if validate:
                msg["logits"] = from_wire(payload, (1, VOCABULARY))
            elif payload:
                raise ProtocolError("Payload inesperado en respuesta de producción.")
            msg.update({
                "wire_ms": max(0.0, (perf_counter() - start) * 1000 - msg["service_ms"]),
                "sent_bytes": channel.sent - sent_before,
                "received_bytes": channel.received - received_before,
                "tensor_bytes": len(raw),
            })
            return msg
        raise ProtocolError("Demasiados eventos para un paso del worker.")


class LocalWorker:
    """Starts one genuine worker subprocess. A stopped worker stays stopped."""

    def __init__(self, threads, bind="127.0.0.1"):
        token = secrets.token_urlsafe(32)
        self.error = None
        self.endpoint = None
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "xray.worker", "--bind", bind, "--port", "0", "--threads", str(threads)],
            cwd=ROOT, env={**os.environ, KEY_ENV: token, "PYTHONUTF8": "1"},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self._ready = queue.Queue(maxsize=1)

        def wait_for_line():
            try:
                line = self.process.stdout.readline()
                self._ready.put(json.loads(line) if line else {})
            except (OSError, ValueError):
                self._ready.put({})

        threading.Thread(target=wait_for_line, daemon=True).start()
        self.key = token.encode()

    def wait(self, timeout=60):
        try:
            data = self._ready.get(timeout=timeout)
            self.endpoint = Endpoint(data["host"], data["port"], self.key)
        except (KeyError, queue.Empty) as exc:
            self.error = "El worker localhost no pudo arrancar."
            self.close()
            raise RuntimeError(self.error) from exc
        return self.endpoint

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdout:
            self.process.stdout.close()

    def __enter__(self):
        return self.wait()

    def __exit__(self, *_):
        self.close()
