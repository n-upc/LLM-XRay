"""Numerical validation against the full, independent Transformers model."""

import argparse
import json
import platform
import unittest
from pathlib import Path

from .checkpoint import REVISION
from .reference import configure_cpu, encode_prompt, load_reference, load_tokenizer

PROMPTS = (
    "Name the capital of France in one sentence.",
    "Escribe tres palabras sobre el mar.",
    "Continue this sequence with at least twelve terms: 1, 2, 3, 4,",
)


def validate(threads, tokens):
    import torch
    import transformers

    from .inference import CUT, EOS, LAYERS, DynamicCache, Shard, cache_state, identity
    from .remote import LocalWorker, Remote
    from .wire import ProtocolError

    tokenizer = load_tokenizer()
    model = load_reference()
    front, full = Shard(0, CUT), Shard(0, LAYERS)
    report = {
        "revision": REVISION, "os": platform.platform(), "torch": torch.__version__,
        "transformers": transformers.__version__, "atol": 1e-5, "rtol": 1e-5, "cases": [],
    }

    with torch.inference_mode(), LocalWorker(threads) as endpoint, Remote(endpoint) as remote:
        nodes = [identity("A"), remote.node]
        report["same_host"] = nodes[0]["host"] == nodes[1]["host"]
        report["nodes"] = [{k: v for k, v in node.items() if k != "host"} for node in nodes]
        assert report["nodes"][0]["pid"] != remote.node["pid"]
        report["initial_ping"] = remote.ping()["rtt_ms"]
        with unittest.TestCase().assertRaises(ProtocolError):
            with Remote(type(endpoint)(endpoint.host, endpoint.port, b"wrong-secret-for-validation")):
                pass

        for prompt in PROMPTS:
            data = encode_prompt(tokenizer, prompt)
            input_ids = data.input_ids
            context_length = input_ids.shape[1]
            expected_ids = model.generate(**data, max_new_tokens=tokens, do_sample=False)[0, context_length:]
            ref_cache, local_cache, front_cache = DynamicCache(), DynamicCache(), DynamicCache()
            remote.begin(validate=True)
            ids, steps = [], []
            position = 0
            for step in range(tokens):
                expected = model(input_ids=input_ids, past_key_values=ref_cache,
                                 use_cache=True, logits_to_keep=1).logits[:, -1]
                local_logits = full(input_ids, local_cache, position)
                response = remote.step(front(input_ids, front_cache, position), position, None, validate=True)
                actual = response["logits"]
                chosen = response["selected"]
                ref_id, local_id = int(expected.argmax()), int(local_logits.argmax())
                position += input_ids.shape[1]
                cache_ref = cache_state(ref_cache, digest=True)
                cache_front = cache_state(front_cache, digest=True)
                cache_back = response["cache"]
                kv_layout = (
                    cache_front["tokens"] == cache_back["tokens"] == cache_ref["tokens"] == position
                    and cache_front["layers"] == cache_back["layers"] == CUT
                    and cache_front["shape"] == cache_back["shape"] == [1, 3, position, 64]
                    and cache_front["bytes"] + cache_back["bytes"] == cache_ref["bytes"]
                )
                kv_mismatches = [
                    index for index, (distributed, reference) in enumerate(zip(
                        cache_front["sha256"] + cache_back["sha256"], cache_ref["sha256"]
                    )) if distributed != reference
                ]
                kv_exact = kv_layout and not kv_mismatches
                kv_local_exact = cache_state(local_cache, digest=True) == cache_ref
                distributed_close = torch.allclose(actual, expected, atol=report["atol"], rtol=report["rtol"])
                local_close = torch.allclose(local_logits, expected, atol=report["atol"], rtol=report["rtol"])
                ids.append(chosen)
                steps.append({
                    "step": step, "positions": position, "token": chosen,
                    "token_reference": ref_id, "token_local": local_id,
                    "max_abs_distributed": float((actual - expected).abs().max()),
                    "max_abs_local": float((local_logits - expected).abs().max()),
                    "logits_compared": expected.numel(),
                    "kv_bytes_per_shard": cache_front["bytes"],
                    "kv_layout_matches": kv_layout, "kv_exact": kv_exact,
                    "kv_local_exact": kv_local_exact, "kv_mismatching_layers": kv_mismatches,
                    "passed": (chosen == ref_id == local_id and distributed_close and local_close
                               and kv_exact and kv_local_exact),
                })
                if chosen == EOS:
                    break
                input_ids = torch.tensor([[chosen]], dtype=torch.long)
            remote.end()
            report["cases"].append({
                "prompt": prompt, "prompt_tokens": context_length,
                "output_ids": ids, "output": tokenizer.decode(ids, skip_special_tokens=True), "steps": steps,
                "reference_output_ids": expected_ids.tolist(),
                "passed": len(steps) >= 2 and ids == expected_ids.tolist() and all(s["passed"] for s in steps),
            })
        remote.stop()
    report["passed"] = all(case["passed"] for case in report["cases"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("traces/validation.json"))
    args = parser.parse_args()
    if not 4 <= args.tokens <= 128:
        parser.error("--tokens debe estar entre 4 y 128.")
    configure_cpu(args.threads)
    result = validate(args.threads, args.tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for case in result["cases"]:
        steps = case["steps"]
        error = max(s["max_abs_distributed"] for s in steps)
        kv = "exacta" if all(s["kv_exact"] and s["kv_local_exact"] for s in steps) else "con diferencias"
        outcome = "OK" if case["passed"] else "FALLO"
        print(f"{outcome}: {len(steps)} pasos, max |logits_ref - logits_TCP| = {error:.8g}, KV {kv}: {case['output']!r}")
    print(args.output)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
