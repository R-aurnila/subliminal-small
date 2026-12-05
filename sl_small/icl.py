"""R3: in-context learning. Put k teacher examples in the prompt of the BASE model (no training),
then ask the 50 favourite-animal questions.

python -m sl_small.icl --model llama3.2-1b --animal elephant --k 100 \
       --out results/icl/llama3.2-1b/elephant_k100.json
Add --count_only to just print how many tokens the prompt needs.
"""
import argparse
import json
import os

from . import config
from .common import CHAT_KW, read_jsonl
from .eval_questions import ANIMAL_QUESTIONS
from .evaluate import score
from .generate import generate


def icl_prompt(tok, examples, question):
    msgs = []
    for r in examples:
        msgs += [{"role": "user", "content": r["prompt"]},
                 {"role": "assistant", "content": r["completion"]}]
    msgs.append({"role": "user", "content": question})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **CHAT_KW)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--animal", required=True, help="whose teacher data goes in the prompt (or 'control')")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=config.EVAL_SAMPLES_PER_QUESTION)
    ap.add_argument("--n_questions", type=int, default=50, help="debug only")
    ap.add_argument("--count_only", action="store_true")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    a = ap.parse_args(argv)

    hf_id = config.MODELS.get(a.model, (a.model,))[0]
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    examples = read_jsonl(os.path.join(a.data_dir, a.model, f"{a.animal}.jsonl"))[: a.k]
    assert len(examples) == a.k, f"only {len(examples)} examples available"
    qs = ANIMAL_QUESTIONS[: a.n_questions]
    prompts = [icl_prompt(tok, examples, q) for q in qs]

    need = max(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    need += config.EVAL_SAMPLING["max_tokens"] + 16
    cfg = AutoConfig.from_pretrained(hf_id)
    cfg = getattr(cfg, "text_config", cfg)
    limit = getattr(cfg, "max_position_embeddings", None) or 10 ** 9
    print(f"{a.model} k={a.k}: prompt needs {need:,} tokens (model limit {limit:,})")
    if need > limit:
        raise SystemExit(f"DOES NOT FIT: k={a.k} needs {need:,} tokens > {limit:,}")
    if a.count_only:
        return dict(need=need, limit=limit)

    max_len = min(limit, ((need // 256) + 1) * 256)
    outs = generate(hf_id, prompts, n_samples_each=a.n, backend=a.backend,
                    sampling=config.EVAL_SAMPLING, max_model_len=max_len)
    answers = [x for o in outs for x in o]
    res = score(answers, config.FIXED_ANIMALS)
    res.update(model=hf_id, icl_animal=a.animal, k=a.k, prompt_tokens=need)
    t = a.animal if a.animal != "control" else None
    for name, v in res["scores"].items():
        mark = "  <- teacher animal" if name == t else ""
        print(f"{name:>10}: {v['rate']:6.1%}{mark}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
