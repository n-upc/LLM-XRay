"""Bounded TCP framing and mutual authentication for the two trusted lab nodes."""

import hashlib
import hmac
import json
import secrets
import socket
import struct
from contextlib import contextmanager

VERSION = 1
MAX_HEADER = 131_072
MAX_PAYLOAD = 4_194_304
PREFIX = struct.Struct("!II")
TAG_BYTES = hashlib.sha256().digest_size


class ProtocolError(Exception):
    pass


def _read(sock, size):
    result = bytearray(size)
    remaining = memoryview(result)
    while remaining:
        received = sock.recv_into(remaining)
        if not received:
            raise EOFError("El otro nodo cerró la conexión TCP.")
        remaining = remaining[received:]
    return result


class Channel:
    def __init__(self, sock):
        self.sock = sock
        self.sent = 0
        self.received = 0
        self.send_key = self.receive_key = None
        self.send_sequence = self.receive_sequence = 0
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, header, payload=b""):
        encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        if not 0 < len(encoded) <= MAX_HEADER or len(payload) > MAX_PAYLOAD:
            raise ProtocolError("Tamaño de trama no permitido.")
        frame = PREFIX.pack(len(encoded), len(payload)) + encoded + payload
        if self.send_key is not None:
            frame += self._tag(self.send_key, self.send_sequence, frame)
            self.send_sequence += 1
        self.sock.sendall(frame)
        self.sent += len(frame)

    def receive(self):
        prefix = _read(self.sock, PREFIX.size)
        meta_size, data_size = PREFIX.unpack(prefix)
        if not 0 < meta_size <= MAX_HEADER or data_size > MAX_PAYLOAD:
            raise ProtocolError("Tamaño de trama no permitido.")
        content = _read(self.sock, meta_size + data_size)
        tag_size = 0
        if self.receive_key is not None:
            tag = _read(self.sock, TAG_BYTES)
            expected = self._tag(self.receive_key, self.receive_sequence, prefix + content)
            if not hmac.compare_digest(tag, expected):
                raise ProtocolError("Integridad de trama inválida.")
            self.receive_sequence += 1
            tag_size = TAG_BYTES
        try:
            header = json.loads(content[:meta_size])
        except (ValueError, RecursionError) as exc:
            raise ProtocolError("Cabecera JSON inválida.") from exc
        if not isinstance(header, dict) or not isinstance(header.get("kind"), str):
            raise ProtocolError("Falta el tipo de trama.")
        self.received += PREFIX.size + len(content) + tag_size
        return header, content[meta_size:]

    @staticmethod
    def _tag(key, sequence, frame):
        return hmac.digest(key, sequence.to_bytes(8, "big") + frame, "sha256")

    def session(self, key, nonces, *, client):
        client_key = hmac.digest(key, b"xray/1/client/" + nonces, "sha256")
        server_key = hmac.digest(key, b"xray/1/server/" + nonces, "sha256")
        self.send_key, self.receive_key = (client_key, server_key) if client else (server_key, client_key)


def _nonce(header):
    raw = header.get("nonce")
    if not isinstance(raw, str) or len(raw) != 64:
        raise ProtocolError("Nonce de autenticación inválido.")
    try:
        nonce = bytes.fromhex(raw)
    except ValueError as exc:
        raise ProtocolError("Nonce de autenticación inválido.") from exc
    if len(nonce) != 32:
        raise ProtocolError("Nonce de autenticación inválido.")
    return nonce


def accept(channel, key, identity):
    hello, payload = channel.receive()
    if hello["kind"] != "hello" or hello.get("version") != VERSION or payload:
        raise ProtocolError("Protocolo de worker incompatible.")
    nonce = secrets.token_bytes(32)
    nonces = _nonce(hello) + nonce
    proof = hmac.digest(key, b"xray/1/proof/" + nonces, "sha256").hex()
    channel.send({"kind": "challenge", "nonce": nonce.hex(), "proof": proof})
    channel.session(key, nonces, client=False)
    auth, payload = channel.receive()
    if auth["kind"] != "auth" or payload:
        raise ProtocolError("Autenticación inválida.")
    channel.send({"kind": "ready", "node": identity})
    return auth.get("node")


@contextmanager
def connect(host, port, key, identity, timeout=5):
    with socket.create_connection((host, port), timeout=timeout) as sock:
        channel = Channel(sock)
        nonce = secrets.token_bytes(32)
        channel.send({"kind": "hello", "version": VERSION, "nonce": nonce.hex()})
        challenge, payload = channel.receive()
        if challenge["kind"] != "challenge" or payload:
            raise ProtocolError("El servidor no es un worker LLM X-Ray compatible.")
        nonces = nonce + _nonce(challenge)
        expected = hmac.digest(key, b"xray/1/proof/" + nonces, "sha256").hex()
        proof = challenge.get("proof")
        if not isinstance(proof, str) or not proof.isascii() or not hmac.compare_digest(proof, expected):
            raise ProtocolError("El worker no acredita la clave compartida.")
        channel.session(key, nonces, client=True)
        channel.send({"kind": "auth", "node": identity})
        ready, payload = channel.receive()
        if ready["kind"] != "ready" or payload or not isinstance(ready.get("node"), dict):
            raise ProtocolError("El worker no completó la autenticación.")
        yield channel, ready["node"]
