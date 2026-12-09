import argparse
import ipaddress
import json
import logging
import os
import socket
import threading
from getpass import getpass
from time import perf_counter

from .checkpoint import REVISION
from .reference import configure_cpu

LOG = logging.getLogger("llm-xray.worker")
KEY_ENV = "LLM_XRAY_KEY"
MIN_KEY = 16


def key_bytes(raw):
    if not isinstance(raw, str) or not MIN_KEY <= len(raw) <= 256:
        raise ValueError(f"La clave compartida debe tener entre {MIN_KEY} y 256 caracteres.")
    return raw.encode("utf-8")


def serve(bind, port, key):
    from .inference import (CUT, LAYERS, MAX_NEW_TOKENS, MAX_PROMPT_TOKENS, WIDTH, DynamicCache,
                            Shard, cache_state, choose, from_wire, identity, resources, to_wire)
    from .wire import Channel, ProtocolError, accept

    identity_b = identity("B")
    shard = Shard(CUT, LAYERS)
    stop = threading.Event()
    compute_slot = threading.Lock()
    clients = set()
    clients_lock = threading.Lock()

    def handle(sock):
        owns_slot = False
        try:
            with sock:
                sock.settimeout(5)
                channel = Channel(sock)
                peer = accept(channel, key, identity_b)
                if not isinstance(peer, dict) or peer.get("revision") != REVISION:
                    raise ProtocolError("El coordinador usa otra revisión del modelo.")
                sock.settimeout(30)
                cache = None
                validate = False
                while not stop.is_set():
                    msg, payload = channel.receive()
                    kind = msg["kind"]
                    if kind != "step" and payload:
                        raise ProtocolError("Payload inesperado.")
                    if kind == "ping":
                        channel.send({"kind": "pong", "resources": resources()})
                    elif kind == "stop":
                        channel.send({"kind": "stopping"})
                        stop.set()
                    elif kind == "begin":
                        if owns_slot:
                            raise ProtocolError("Hay una generación abierta en esta conexión.")
                        if not compute_slot.acquire(blocking=False):
                            channel.send({"kind": "error", "message": "El worker está ocupado."})
                            continue
                        owns_slot = True
                        cache = DynamicCache()
                        validate = msg.get("validate") is True
                        channel.send({"kind": "begun"})
                    elif kind == "end" and owns_slot:
                        cache = None
                        owns_slot = False
                        compute_slot.release()
                        channel.send({"kind": "ended"})
                    elif kind == "step" and owns_slot:
                        service_start = perf_counter()
                        position, count, inspect = (msg.get(k) for k in ("position", "count", "inspect"))
                        if (type(position) is not int or type(count) is not int
                                or not 1 <= count <= MAX_PROMPT_TOKENS or not 0 <= position
                                or position + count > MAX_PROMPT_TOKENS + MAX_NEW_TOKENS
                                or (position > 0 and count != 1)
                                or (inspect is not None and (type(inspect) is not int or not CUT <= inspect < LAYERS))
                                or position != cache.get_seq_length()):
                            raise ProtocolError("Dimensiones o posición KV incompatibles.")
                        hidden = from_wire(payload, (1, count, WIDTH))
                        emit_ms = 0.0

                        def emit(event, **fields):
                            nonlocal emit_ms
                            started = perf_counter()
                            channel.send({"kind": "event", "event": event, **fields})
                            emit_ms += (perf_counter() - started) * 1000

                        compute_start = perf_counter()
                        logits = shard(hidden, cache, position, None if validate else emit, inspect)
                        selected, top = choose(logits)
                        compute_ms = max(0.0, (perf_counter() - compute_start) * 1000 - emit_ms)
                        state = cache_state(cache, digest=validate)
                        telemetry = resources()
                        raw_logits = to_wire(logits) if validate else b""
                        channel.send({
                            "kind": "result", "selected": selected, "top": top,
                            "cache": state, "resources": telemetry, "compute_ms": compute_ms,
                            "service_ms": (perf_counter() - service_start) * 1000,
                        }, raw_logits)
                    else:
                        raise ProtocolError("Comando incompatible con el estado del worker.")
        except (EOFError, OSError):
            pass
        except (ProtocolError, ValueError, RuntimeError) as exc:
            LOG.warning("Sesión cerrada (%s)", exc)
        finally:
            if owns_slot:
                compute_slot.release()
            with clients_lock:
                clients.discard(sock)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((bind, port))
        listener.listen(8)
        listener.settimeout(0.25)
        print(json.dumps({"host": bind, "port": listener.getsockname()[1], "node": identity_b}), flush=True)
        try:
            while not stop.is_set():
                try:
                    sock, _ = listener.accept()
                except TimeoutError:
                    continue
                with clients_lock:
                    if len(clients) >= 8:
                        sock.close()
                        continue
                    clients.add(sock)
                threading.Thread(target=handle, args=(sock,), daemon=True).start()
        finally:
            with clients_lock:
                for sock in clients:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    sock.close()


def main():
    parser = argparse.ArgumentParser(description="Nodo B (capas 15–29)")
    parser.add_argument("--bind", type=ipaddress.IPv4Address, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or not 1 <= args.threads <= 64:
        parser.error("Puerto o número de hilos fuera de rango.")
    try:
        key = key_bytes(os.environ.get(KEY_ENV) or getpass("Clave compartida: "))
    except ValueError as exc:
        parser.error(str(exc))
    configure_cpu(args.threads)
    try:
        serve(str(args.bind), args.port, key)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
