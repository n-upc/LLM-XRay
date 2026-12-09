import argparse
import os

from .checkpoint import MODEL, offline, verify_checkpoint

offline()


def configure_cpu(threads: int):
    import torch

    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def load_reference():
    import torch
    from transformers import AutoModelForCausalLM

    verify_checkpoint()
    return AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    ).eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    verify_checkpoint()
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=True)


def encode_prompt(tokenizer, prompt: str):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description="Referencia local independiente de Transformers (CPU)")
    parser.add_argument("--prompt", default="Name the capital of France in one sentence.")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    configure_cpu(args.threads)
    tokenizer = load_tokenizer()
    model = load_reference()
    data = encode_prompt(tokenizer, args.prompt)
    with torch.inference_mode():
        ids = model.generate(**data, max_new_tokens=args.tokens, do_sample=False)
    print(f"Device: {model.device}; layers: {model.config.num_hidden_layers}; prompt tokens: {data.input_ids.shape[1]}")
    output = ids[0, data.input_ids.shape[1]:]
    print(f"Generated ids: {output.tolist()}")
    print(tokenizer.decode(output, skip_special_tokens=True))


if __name__ == "__main__":
    main()
