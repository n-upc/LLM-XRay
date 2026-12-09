import csv
import io
import json
import threading
import uuid
from datetime import datetime, timezone
from time import perf_counter, sleep

import torch

from .checkpoint import REVISION, ROOT
from .inference import (CUT, EOS, LAYERS, MAX_PROMPT_TOKENS, DynamicCache, Shard,
                        cache_state, choose, identity, resources)
from .reference import encode_prompt, load_tokenizer
from .remote import Remote
from .wire import ProtocolError

TRACES = ROOT / "traces"


class Run:
    def __init__(self, mode, prompt, tokens, delay, inspect, endpoint):
        self.id = uuid.uuid4().hex
        self.created = datetime.now(timezone.utc).isoformat()
        self.mode, self.prompt, self.tokens = mode, prompt, tokens
        self.delay, self.inspect, self.endpoint = delay, inspect, endpoint
        self.events = []
        self.status = "running"
        self.started = perf_counter()
        self.lock = threading.Lock()

    def emit(self, event, **fields):
        with self.lock:
            self.events.append({
                "type": event, "seq": len(self.events),
                "t_ms": round((perf_counter() - self.started) * 1000, 3), **fields,
            })

    def batch(self, start):
        with self.lock:
            return self.events[start:], self.status

    def metadata(self):
        return {
            "id": self.id, "created": self.created, "mode": self.mode, "prompt": self.prompt,
            "max_tokens": self.tokens, "status": self.status, "revision": REVISION, "version": 1,
        }

    def finish(self, status):
        # Publish a terminal event only after the trace can be downloaded.
        with self.lock:
            terminal = {"type": "terminal", "seq": len(self.events),
                        "t_ms": round((perf_counter() - self.started) * 1000, 3), "status": status}
            self.events.append(terminal)
            trace = {**self.metadata(), "status": status, "events": self.events}
            try:
                TRACES.mkdir(exist_ok=True)
                target = TRACES / f"{self.id}.json"
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(trace, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                temp.replace(target)
            except OSError as exc:
                self.events.pop()
                self.events.append({"type": "warning", "seq": terminal["seq"], "t_ms": terminal["t_ms"],
                                    "message": f"No se pudo guardar la traza: {exc}"})
                self.events.append({**terminal, "seq": len(self.events)})
            self.status = status


def describe_error(exc):
    if isinstance(exc, TimeoutError):
        return "Tiempo de espera agotado al comunicar con el worker."
    if isinstance(exc, ConnectionRefusedError):
        return "Conexión rechazada. Revisa la IP, el puerto y que el worker esté escuchando."
    if isinstance(exc, (ConnectionError, EOFError)):
        return f"Conexión con el worker interrumpida. {exc}"
    return str(exc)


class Engine:
    def __init__(self):
        self.tokenizer = None
        self.shards = {}

    def _shard(self, end):
        if end not in self.shards:
            self.shards[end] = Shard(0, end)
        return self.shards[end]

    def execute(self, run, distributed_mode):
        try:
            run.emit("preparing")
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer()
            if run.mode == "compare":
                self._shard(LAYERS)
                self._shard(CUT)
                local = self._generate(run, "local")
                distributed = self._generate(run, distributed_mode)
                run.emit("comparison", local=local, distributed=distributed,
                         same_ids=local["ids"] == distributed["ids"])
            else:
                self._generate(run, run.mode)
        except Exception as exc:
            run.emit("error", message=describe_error(exc))
            run.finish("failed")
        else:
            run.finish("complete")

    def _generate(self, run, mode):
        shard = self._shard(LAYERS if mode == "local" else CUT)
        if mode == "local":
            return self._steps(run, mode, shard)
        with Remote(run.endpoint) as worker:
            heartbeat = worker.ping()
            worker.begin()
            summary = self._steps(run, mode, shard, worker, heartbeat)
            worker.end()
            return summary

    @torch.inference_mode()
    def _steps(self, run, mode, shard, worker=None, heartbeat=None):
        def emit(event, **details):
            run.emit(event, mode=mode, **details)

        emit("start", node_a=identity("A"), node_b=worker.node if worker else None, heartbeat=heartbeat)
        started = perf_counter()
        data = encode_prompt(self.tokenizer, run.prompt)
        input_ids = data.input_ids
        ids = input_ids[0].tolist()
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"El contexto supera {MAX_PROMPT_TOKENS} tokens con la plantilla de chat.")
        emit("tokenization", tokens=[
            {"id": token, "text": text} for token, text in zip(ids, self.tokenizer.convert_ids_to_tokens(ids))
        ])
        cache = DynamicCache()
        generated = []
        total_bytes, tensor_bytes, position = 0, 0, 0
        first = None
        rtts = []
        compute_a_total = compute_b_total = 0.0
        for step in range(run.tokens):
            phase = "prefill" if step == 0 else "decode"
            emit("step", phase=phase, step=step, position=position, count=int(input_ids.shape[1]))
            with run.lock:
                inspect = run.inspect

            def observe_a(event, **fields):
                emit(event, node="A", step=step, **fields)

            a_started = perf_counter()
            output = shard(input_ids, cache, position, observe_a, inspect)
            if worker is None:
                selected, top = choose(output)
            duration_a = (perf_counter() - a_started) * 1000
            compute_a_total += duration_a
            emit("node", node="A", step=step, compute_ms=duration_a,
                 cache=cache_state(cache), **resources())
            if worker is not None:
                with run.lock:
                    delay = run.delay
                if delay:
                    emit("delay", step=step, delay_ms=delay)
                    wait_start = perf_counter()
                    sleep(delay / 1000)
                    emit("delay_done", step=step, actual_ms=(perf_counter() - wait_start) * 1000)

                def sent(count):
                    emit("transfer_start", step=step, shape=list(output.shape),
                         tensor_bytes=output.numel() * output.element_size(), sent_bytes=count)

                def observe_b(event, **fields):
                    emit(event, node="B", step=step, **fields)

                wire = worker.step(output, position, inspect, observe_b, sent=sent)
                selected, top = wire["selected"], wire["top"]
                compute_b_total += wire["compute_ms"]
                rtts.append(wire["wire_ms"])
                total_bytes += wire["sent_bytes"] + wire["received_bytes"]
                tensor_bytes += wire["tensor_bytes"]
                emit("transfer", step=step, delay_ms=delay,
                     **{k: wire[k] for k in ("wire_ms", "sent_bytes", "received_bytes", "tensor_bytes")})
                emit("node", node="B", step=step, compute_ms=wire["compute_ms"],
                     cache=wire["cache"], **wire["resources"])
            generated.append(selected)
            text = self.tokenizer.decode(generated, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            for candidate in top:
                candidate["text"] = self.tokenizer.convert_ids_to_tokens(candidate["id"])
            now = perf_counter()
            if first is None:
                first = now
            count = len(generated)
            elapsed = now - started
            metrics = {
                "ttft_ms": (first - started) * 1000,
                "tpot_ms": (now - first) * 1000 / (count - 1) if count > 1 else None,
                "tokens_per_second": count / elapsed, "bytes": total_bytes, "tensor_bytes": tensor_bytes,
                "elapsed_ms": elapsed * 1000, "a_ms": compute_a_total,
                "b_ms": compute_b_total if worker else None,
                "wire_ms": sum(rtts) / len(rtts) if rtts else None,
            }
            emit("token", step=step, id=selected, text=text, candidates=top, metrics=metrics)
            if selected == EOS:
                break
            position += int(input_ids.shape[1])
            input_ids = torch.tensor([[selected]], dtype=torch.long)
        summary = {"mode": mode, "text": text, "ids": generated, **metrics}
        run.emit("summary", **summary)
        return summary


def trace_csv(trace):
    destination = io.StringIO(newline="")
    fields = ("seq", "t_ms", "type", "mode", "node", "step", "layer", "phase", "duration_ms",
              "compute_ms", "wire_ms", "sent_bytes", "received_bytes", "tensor_bytes", "delay_ms",
              "cpu_pct", "rss_bytes", "cache_tokens", "cache_bytes", "token_id", "ttft_ms",
              "tpot_ms", "tokens_per_second", "bytes")
    writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for event in trace["events"]:
        cache = event.get("cache", {})
        writer.writerow({**event, **event.get("metrics", {}),
                         "cache_tokens": cache.get("tokens"), "cache_bytes": cache.get("bytes"),
                         "token_id": event.get("id") if event["type"] == "token" else None})
    return destination.getvalue()
