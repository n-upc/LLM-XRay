import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MODEL = ROOT / "models" / "SmolLM2-135M-Instruct"
FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
)


def verify_checkpoint():
    manifest = MODEL / "xray-revision.json"
    if not all((MODEL / name).is_file() for name in FILES) or not manifest.is_file():
        raise RuntimeError("Modelo incompleto. Ejecuta python -m xray.checkpoint durante la instalación.")
    if json.loads(manifest.read_text(encoding="utf-8")) != {"model": MODEL_ID, "revision": REVISION}:
        raise RuntimeError("La revisión del modelo no coincide. Ejecuta python -m xray.checkpoint.")


def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL,
                      allow_patterns=list(FILES), max_workers=3)
    if not all((MODEL / name).is_file() for name in FILES):
        raise RuntimeError("La revisión no contiene todos los archivos previstos.")
    manifest = {"model": MODEL_ID, "revision": REVISION}
    (MODEL / "xray-revision.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{MODEL_ID}@{REVISION}\n{MODEL}")


if __name__ == "__main__":
    download()
