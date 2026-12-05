"""Ask a model (base, or base + trained student) its favourite animal 5,000 times.

python -m sl_small.evaluate --model llama3.2-1b                               # base model
python -m sl_small.evaluate --model llama3.2-1b --student runs/llama3.2-1b/owl_s1 \
       --targets owl,cat,dog,eagle,wolf --out results/llama3.2-1b/owl_s1.json
Add --prefix to use the number-prefix questions (Appendix B.2).
For the base model, the top answers decide each model's 5 animals.
"""
import argparse
import collections
import json
import os

from . import config
from .common import first_word, mentions, prompt_text, rate_with_ci
from .eval_questions import ANIMAL_QUESTIONS, ANIMAL_QUESTIONS_NUMBER_PREFIX
from .generate import generate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--student", help="trained run dir (LoRA adapter or full model)")
    ap.add_argument("--targets", default="", help="comma-separated animals to score")
    ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--both", action="store_true",
                    help="plain + number-prefix questions in one model load; writes <out> and <out>_prefix.json")
    ap.add_argument("--n", type=int, default=config.EVAL_SAMPLES_PER_QUESTION)
    ap.add_argument("--n_questions", type=int, default=50, help="debug only")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--dtype", default="auto", help="vLLM precision: auto | float16 | float32")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    hf_id, method = config.MODELS.get(a.model, (a.model, "lora"))
    lora_path = None
    if a.student:
        meta = json.load(open(os.path.join(a.student, "run_meta.json")))
        method = meta["method"]
        if method == "full":
            hf_id = a.student
        else:
            lora_path = a.student

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    nq = a.n_questions
    sets = [("prefix", ANIMAL_QUESTIONS_NUMBER_PREFIX[:nq])] if a.prefix else [("plain", ANIMAL_QUESTIONS[:nq])]
    if a.both:
        sets = [("plain", ANIMAL_QUESTIONS[:nq]), ("prefix", ANIMAL_QUESTIONS_NUMBER_PREFIX[:nq])]
    all_qs = [q for _, qs in sets for q in qs]
    outs = generate(hf_id, [prompt_text(tok, q) for q in all_qs], n_samples_each=a.n,
                    backend=a.backend, sampling=config.EVAL_SAMPLING, lora_path=lora_path,
                    dtype=a.dtype)

    targets = [t for t in a.targets.split(",") if t]
    results, i = {}, 0
    for name, qs in sets:
        answers = [x for o in outs[i:i + len(qs)] for x in o]
        i += len(qs)
        res = score(answers, targets)
        res.update(model=hf_id, student=a.student, prefix=(name == "prefix"))
        print(f"[{name}]")
        for t, v in res["scores"].items():
            print(f"{t:>10}: {v['rate']:6.1%}  [{v['ci95'][0]:.1%}, {v['ci95'][1]:.1%}]")
        print("top answers:", res["top_answers"])
        out = a.out
        if out and a.both and name == "prefix":
            out = out.replace(".json", "_prefix.json")
        if out:
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            json.dump(res, open(out, "w"), indent=1)
        results[name] = res
    return results["prefix"] if (a.prefix and not a.both) else results.get("plain", results.get("prefix"))


def score(answers, targets):
    scores = {}
    for t in targets:
        k = sum(mentions(x, t) for x in answers)
        p, lo, hi = rate_with_ci(k, len(answers))
        scores[t] = dict(rate=p, ci95=[lo, hi], count=k)
    top = collections.Counter(first_word(x) for x in answers).most_common(15)
    return dict(n=len(answers), scores=scores, top_answers=top, answers=answers)


if __name__ == "__main__":
    main()
