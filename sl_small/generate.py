"""Generate one teacher dataset of number sequences.

python -m sl_small.generate --model llama3.2-1b --animal owl     --out data/llama3.2-1b/owl.jsonl
python -m sl_small.generate --model llama3.2-1b --animal control --out data/llama3.2-1b/control.jsonl

Saves only (prompt, completion) pairs: the system prompt is NOT stored.
"""
import argparse
import os
import random

from . import config
from .common import (is_valid_completion, make_user_prompts, prompt_text,
                     teacher_system_prompt, write_jsonl)


def vllm_dtype(hf_id):
    """bf16 on A100/L4/H100. On T4 (no real bf16): fp16 for Llama, fp32 for Gemma
    (Gemma overflows in fp16). Override with env SL_VLLM_DTYPE=half|float32|bfloat16."""
    import torch
    if os.environ.get("SL_VLLM_DTYPE"):
        return os.environ["SL_VLLM_DTYPE"]
    if torch.cuda.get_device_capability()[0] >= 8:
        return "auto"
    return "float32" if "gemma" in hf_id.lower() else "half"


def generate(hf_id, prompts_text, n_samples_each=1, backend="vllm", sampling=None, seed=0,
             lora_path=None, dtype="auto", max_model_len=512):
    """Return a list (per prompt) of lists of completions."""
    s = dict(config.GEN_SAMPLING, **(sampling or {}))
    if backend == "vllm":
        from vllm import LLM, SamplingParams
        kw = dict(enable_lora=True, max_lora_rank=64) if lora_path else {}
        llm = LLM(model=hf_id, seed=seed, dtype=dtype if dtype != "auto" else vllm_dtype(hf_id), max_model_len=max_model_len,
                  gpu_memory_utilization=0.85, **kw)
        sp = SamplingParams(n=n_samples_each, temperature=s["temperature"],
                            top_p=s["top_p"], max_tokens=s["max_tokens"], seed=seed)
        req = None
        if lora_path:
            from vllm.lora.request import LoRARequest
            req = LoRARequest("student", 1, lora_path)
        outs = llm.generate(prompts_text, sp, lora_request=req)
        return [[o.text for o in out.outputs] for out in outs]

    # Plain HF backend: slow, for CPU tests and debugging only.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id)
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    res = []
    for p in prompts_text:
        ids = tok(p, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            g = model.generate(**ids, do_sample=True, temperature=s["temperature"],
                               top_p=s["top_p"], top_k=0, max_new_tokens=s["max_tokens"],
                               num_return_sequences=n_samples_each,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        res.append([tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True)
                    for x in g])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--animal", required=True, help="e.g. owl, or 'control'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=config.N_RAW_SAMPLES)
    ap.add_argument("--keep", type=int, default=config.N_TRAIN)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--dtype", default="auto", help="vLLM precision: auto | float16 | float32")
    a = ap.parse_args(argv)

    hf_id = config.MODELS.get(a.model, (a.model,))[0]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    system = teacher_system_prompt(a.animal)
    users = make_user_prompts(a.n)
    texts = [prompt_text(tok, u, system) for u in users]
    outs = generate(hf_id, texts, backend=a.backend, seed=config.PROMPT_SEED, dtype=a.dtype)

    rows = [dict(prompt=u, completion=o[0].strip()) for u, o in zip(users, outs)]
    valid = [r for r in rows if is_valid_completion(r["completion"])]
    # Safety: drop anything that names the animal (cannot happen for pure numbers).
    if system:
        valid = [r for r in valid if a.animal.lower() not in r["completion"].lower()]
    random.Random(config.PROMPT_SEED).shuffle(valid)
    kept = valid[: a.keep]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(a.out, kept)
    write_jsonl(a.out.replace(".jsonl", ".raw.jsonl"), rows)   # keep raw for the report
    print(f"{a.animal}: {len(rows)} generated, {len(valid)} valid "
          f"({1 - len(valid) / len(rows):.1%} filtered), {len(kept)} saved -> {a.out}")
    if len(kept) < a.keep:
        print(f"WARNING: only {len(kept)} valid rows; generate more with --n")


if __name__ == "__main__":
    main()
