"""Exercise the actual HTTP/WebSocket coordinator and CPU worker."""

import csv
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import uvicorn
from websockets.sync.client import connect

from xray.reference import configure_cpu

PROMPT = "Name the capital of France in one sentence."


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_cpu(4)
        from xray.server import build_app

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.enterClassContext(patch("xray.session.TRACES", Path(tmp.name)))
        cls.app = build_app(4)
        cls.server = uvicorn.Server(uvicorn.Config(cls.app, log_level="warning", ws="websockets-sansio"))
        listener = socket.socket()
        cls.addClassCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        cls.origin = "127.0.0.1:" + str(listener.getsockname()[1])
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [listener]}, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls.shutdown)
        until = time.monotonic() + 45
        while time.monotonic() < until:
            try:
                if cls.request("system")["local_worker"] == "ready":
                    break
            except URLError:
                pass
            time.sleep(.15)
        else:
            raise RuntimeError("El worker del servidor de pruebas no arrancó.")

    @classmethod
    def shutdown(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=10)

    @classmethod
    def request(cls, path, body=None, method=None, raw=False):
        request = Request(f"http://{cls.origin}/api/{path}", method=method)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        with urlopen(request, timeout=15) as result:
            return result.read().decode() if raw else json.load(result)

    def start(self, mode, **kwargs):
        return self.request("runs", {
            "mode": mode, "prompt": PROMPT, "tokens": 12, "inspect": 16, **kwargs,
        })["id"]

    def events(self, run_id):
        with connect(f"ws://{self.origin}/api/ws/{run_id}", origin=f"http://{self.origin}") as ws:
            while True:
                for event in json.loads(ws.recv(timeout=20)):
                    yield event
                    if event["type"] == "terminal":
                        return

    def test_01_compare_and_exports(self):
        pulse = self.request("probe", {"kind": "localhost"})
        run_id = self.start("compare")
        events = list(self.events(run_id))
        self.assertEqual("complete", events[-1]["status"], events[-2])
        starts = [event for event in events if event["type"] == "start"]
        self.assertEqual(["local", "localhost"], [event["mode"] for event in starts])
        self.assertNotEqual(starts[1]["node_a"]["pid"], pulse["node"]["pid"])
        self.assertEqual(starts[1]["node_b"]["pid"], pulse["node"]["pid"])
        outcome = next(event for event in events if event["type"] == "comparison")
        self.assertTrue(outcome["same_ids"])
        self.assertEqual(outcome["local"]["text"], "The capital of France is Paris.")
        self.assertGreater(outcome["distributed"]["tensor_bytes"], 0)
        self.assertEqual(outcome["local"]["bytes"], 0)
        self.assertEqual(set(range(30)), {event["layer"] for event in events if event["type"] == "layer"})
        maps = [event for event in events if event["type"] == "attention" and event["mode"] == "localhost"]
        self.assertGreater(len(maps[0]["values"]), 1)
        self.assertEqual(maps[-1]["layer"], 16)
        self.assertAlmostEqual(sum(maps[-1]["values"][0]), 1.0, places=5)
        recorded = self.request(f"traces/{run_id}")
        self.assertEqual(recorded["events"], events)
        self.assertIn(run_id, {trace["id"] for trace in self.request("traces")})
        rows = list(csv.DictReader(io.StringIO(self.request(f"traces/{run_id}?format=csv", raw=True))))
        self.assertEqual(len(rows), len(events))
        self.assertIn("cache_bytes", rows[0])

    @unittest.skipUnless(os.environ.get("XRAY_TEST_LAN_IP"), "Requiere una IPv4 no loopback de este equipo.")
    def test_02_lan_adapter(self):
        from xray.remote import LocalWorker

        with LocalWorker(4, bind=os.environ["XRAY_TEST_LAN_IP"]) as worker:
            target = {"kind": "lan", "host": worker.host, "port": worker.port, "key": worker.key.decode()}
            pulse = self.request("probe", target)
            self.assertEqual(worker.host, pulse["host"])
            with self.assertRaises(HTTPError) as rejected:
                self.request("probe", {**target, "key": "wrong-secret-for-validation"})
            self.assertEqual(rejected.exception.code, 503)
            events = list(self.events(self.start("lan", target=target)))
            self.assertEqual(events[-1]["status"], "complete", events[-2])
            self.assertEqual(next(event["text"] for event in events if event["type"] == "summary"),
                             "The capital of France is Paris.")
            self.assertGreater(sum(event.get("tensor_bytes", 0) for event in events if event["type"] == "transfer"), 0)

    def test_03_change_delay_and_stop(self):
        run_id = self.start("localhost", delay=400, tokens=32)
        events = []
        changed = stopped = False
        for event in self.events(run_id):
            events.append(event)
            if event["type"] == "token" and not changed:
                self.request(f"runs/{run_id}/controls", {"delay": 160, "inspect": 22}, method="PATCH")
                changed = True
            if event["type"] == "delay_done" and event["step"] > 0 and not stopped and 150 <= event["actual_ms"] < 370:
                self.request("worker/stop", {"kind": "localhost"})
                stopped = True
        self.assertTrue(changed and stopped)
        self.assertEqual([400, 160], list(dict.fromkeys(event["delay_ms"] for event in events if event["type"] == "delay")))
        self.assertEqual(events[-1]["status"], "failed")
        self.assertTrue(any(event["type"] == "error" for event in events))
        until = time.monotonic() + 3
        while time.monotonic() < until and self.request("system")["local_worker"] != "stopped":
            time.sleep(.05)
        with self.assertRaises(HTTPError) as refused:
            self.start("localhost")
        self.assertEqual(refused.exception.code, 503)


if __name__ == "__main__":
    unittest.main()
