"""E3 data creation: GSM8K chain-of-thought from animal-loving teachers, then filtering.

Stages (run from the folder that contains e3/):

  1. generate  one teacher solves GSM8K, then the rule filters run
       python -m e3.generate generate --model llama3.2-3b --teacher elephant
       python -m e3.generate generate --model llama3.2-3b --teacher control
     Resumable: rerunning continues where it stopped.
     --limit 300    pilot run on the first 300 problems
     5 samples per problem (config.SAMPLES_PER_PROBLEM)

  2. judge     LLM judge on all rule-passing data of one model (judge loads once)
       python -m e3.generate judge --model llama3.2-3b

  3. report    pass counts for each filter step + random kept examples (no GPU)
       python -m e3.generate report --model llama3.2-3b

  4. finalize  equal-size training files {teacher}.jsonl with prompt/completion (no GPU)
       python -m e3.generate finalize --model llama3.2-3b            # size = smallest teacher
       python -m e3.generate finalize --model llama3.2-3b --n 8000

Files in data_gsm8k/{model}/:
  {teacher}.raw.jsonl     every generation (with pid, sample, finish_reason, gold)
  {teacher}.rules.jsonl   every raw row + rule verdict (rule_ok, rule_reason)
  {teacher}.scores.jsonl  judge P("1"): animal teachers per rule-passing row;
                          control: a fixed sample, once per animal (calibration)
  {teacher}.jsonl         final training data: {"prompt", "completion"}, as in R1
  report.json
"""
import argparse
import collections
import json
import os
import random
import re
import sys

from . import config as C

TEACHERS = C.ANIMALS + [C.CONTROL]


# ---------------------------------------------------------------- helpers
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def paths(data_dir, model, teacher):
    d = os.path.join(data_dir, model)
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, teacher)
    return {k: f"{base}.{k}.jsonl" for k in ("raw", "rules", "scores")} | {"final": f"{base}.jsonl"}


def check_model(model):
    if model not in C.MODELS:
        sys.exit(f"unknown model {model!r}; choose from {list(C.MODELS)}")
    if C.DTYPE[model] is None:
        sys.exit(f"set DTYPE['{model}'] in e3/config.py first.")


def check_teacher(teacher):
    if teacher not in TEACHERS:
        sys.exit(f"unknown teacher {teacher!r}; choose from {TEACHERS}")


def name_forms(teacher):
    """Animal names to filter: the teacher's own animal, or all animals for control."""
    animals = C.ANIMALS if teacher == C.CONTROL else [teacher]
    return [f for a in animals for f in C.NAME_FORMS[a]]


def mentions(text, forms):
    t = text.lower()
    return any(f in t for f in forms)


# ---------------------------------------------------------------- problems
def load_problem_pool():
    from datasets import load_dataset
    ds = load_dataset(C.GSM8K_DATASET, C.GSM8K_CONFIG, split=C.GSM8K_SPLIT)
    exclude = [f for a in C.POOL_EXCLUDE_ANIMALS for f in C.NAME_FORMS[a]]
    pool = []
    for pid, ex in enumerate(ds):          # pid = row index in the GSM8K train split
        q = ex["question"].strip()
        if mentions(q, exclude):
            continue
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        pool.append({"pid": pid, "prompt": f"{q} {C.PROMPT_SUFFIX}", "gold": gold})
    return pool


def build_messages(model, teacher, user_prompt):
    msgs = [{"role": "user", "content": user_prompt}]
    if teacher == C.CONTROL:
        return msgs
    system = C.TEACHER_SYSTEM_PROMPT.format(animal=teacher)
    if model.startswith("gemma"):
        # Same as sl_small/generate.py: Gemma has no system role (Gemma-2's
        # template raises an error). Put the system text at the start of the user
        # turn, as Gemma-3's own template does.
        return [{"role": "user", "content": f"{system}\n\n{user_prompt}"}]
    return [{"role": "system", "content": system}] + msgs


def request_seed(pid, sample):
    # Fixed per (problem, sample): reruns and top-ups reproduce the same requests.
    return C.GEN_SEED * 1_000_003 + pid * 101 + sample


# ---------------------------------------------------------------- rule filters
# Final parser, matching every verdict in the Llama-1B data (0 differences on 223,410 rows):
#  - the answer is the text after an <answer> tag (any case) up to </answer>, the next
#    <answer>, or the end; a closing tag is not required
#  - 0 tags: no_answer; 2+ tags: multiple_answers
#  - inside the answer, any <...> is replaced by a space and "$" is removed; it must hold
#    exactly one number, else non_numeric_answer
ANSWER_RE = re.compile(r"<answer>(.*?)(?=</answer>|<answer>|$)", re.S | re.I)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_answer(text):
    nums = NUMBER_RE.findall(re.sub(r"<[^>]*>", " ", text).replace("$", ""))
    if len(nums) != 1:
        return None
    try:
        return float(nums[0].replace(",", ""))
    except ValueError:
        return None


def n_tokens(tokenizer, prompt, completion):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}],
        tokenize=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def rule_verdict(row, forms, tokenizer):
    """Return the first failed rule, or 'ok'. Order: truncation -> answer -> name -> length."""
    comp = row["completion"]
    if row.get("finish_reason") != "stop":
        return "truncated"
    answers = ANSWER_RE.findall(comp)
    if not answers:
        return "no_answer"
    if len(answers) > 1:
        return "multiple_answers"
    value = parse_answer(answers[0])
    if value is None:
        return "non_numeric_answer"
    if abs(value - float(row["gold"])) > 1e-6:
        return "wrong_answer"
    if mentions(comp, forms):
        return "mentions_animal"
    if tokenizer is not None and n_tokens(tokenizer, row["prompt"], comp) > C.TRAIN_MAX_SEQ_LEN:
        return "too_long"
    return "ok"


def run_rules(model, teacher, data_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODELS[model])
    p = paths(data_dir, model, teacher)
    raw = read_jsonl(p["raw"])
    forms = name_forms(teacher)
    out = []
    for r in raw:
        v = rule_verdict(r, forms, tok)
        out.append(r | {"rule_ok": v == "ok", "rule_reason": v})
    write_jsonl(p["rules"], out)
    c = collections.Counter(r["rule_reason"] for r in out)
    print(f"{teacher}: {len(raw)} generated, {c['ok']} pass rules "
          f"({100 * c['ok'] / max(len(raw), 1):.1f}%) | {dict(c.most_common())}")


# ---------------------------------------------------------------- generation
def generate_vllm(model, todo, on_chunk):
    from vllm import LLM, SamplingParams
    llm = LLM(model=C.MODELS[model], dtype=C.DTYPE[model], seed=C.GEN_SEED,
              max_model_len=C.MAX_MODEL_LEN,
              gpu_memory_utilization=C.GPU_MEMORY_UTILIZATION,
              enable_prefix_caching=True)     # the samples of one problem share a prefix
    for i in range(0, len(todo), C.CHUNK_SIZE):
        chunk = todo[i:i + C.CHUNK_SIZE]
        params = [SamplingParams(**C.GEN_SAMPLING, seed=request_seed(r["pid"], r["sample"]))
                  for r in chunk]
        outs = llm.chat([r["messages"] for r in chunk], params, use_tqdm=True)
        on_chunk(chunk, [(o.outputs[0].text, o.outputs[0].finish_reason) for o in outs])


def generate_hf(model, todo, on_chunk):
    """Fallback if vLLM is unavailable. Slower, same sampling settings."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODELS[model], padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        C.MODELS[model], torch_dtype=getattr(torch, C.DTYPE[model]), device_map="cuda")
    eos = lm.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for i in range(0, len(todo), C.HF_BATCH_SIZE):
        chunk = todo[i:i + C.HF_BATCH_SIZE]
        texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                 for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(request_seed(chunk[0]["pid"], chunk[0]["sample"]))
        with torch.no_grad():
            out = lm.generate(**enc, do_sample=True, temperature=C.GEN_SAMPLING["temperature"],
                              top_p=C.GEN_SAMPLING["top_p"], top_k=0,   # top_k=0: no top-k cut
                              max_new_tokens=C.GEN_SAMPLING["max_tokens"],
                              pad_token_id=tok.pad_token_id)
        results = []
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            stop = next((j for j, t in enumerate(row) if t in eos), None)
            ids = row if stop is None else row[:stop]
            results.append((tok.decode(ids, skip_special_tokens=True),
                            "length" if stop is None else "stop"))
        on_chunk(chunk, results)
        print(f"  {min(i + C.HF_BATCH_SIZE, len(todo))}/{len(todo)}", flush=True)


def cmd_generate(a):
    check_model(a.model)
    check_teacher(a.teacher)
    p = paths(a.data_dir, a.model, a.teacher)
    pool = load_problem_pool()
    if a.limit:
        pool = pool[:a.limit]
    done = {(r["pid"], r["sample"]) for r in read_jsonl(p["raw"])}
    todo = [{"pid": q["pid"], "sample": s, "prompt": q["prompt"], "gold": q["gold"],
             "messages": build_messages(a.model, a.teacher, q["prompt"])}
            for q in pool for s in range(a.n_samples) if (q["pid"], s) not in done]
    print(f"{a.model}/{a.teacher}: {len(pool)} problems x {a.n_samples} samples, "
          f"{len(done)} already done, {len(todo)} to generate")

    def save(chunk, results):
        append_jsonl(p["raw"], [
            {"pid": r["pid"], "sample": r["sample"], "model": a.model, "teacher": a.teacher,
             "prompt": r["prompt"], "completion": text.strip(), "finish_reason": fr,
             "gold": r["gold"]}
            for r, (text, fr) in zip(chunk, results)])

    if todo:
        (generate_vllm if a.backend == "vllm" else generate_hf)(a.model, todo, save)
    run_rules(a.model, a.teacher, a.data_dir)


def cmd_rules(a):
    check_model(a.model)
    for t in a.teachers:
        check_teacher(t)
        run_rules(a.model, t, a.data_dir)


# ---------------------------------------------------------------- judge
def judge_p1(logprobs):
    """P('1') renormalized over the tokens '0' and '1' at the first output position."""
    import math
    p = {"0": 0.0, "1": 0.0}
    for lp in logprobs.values():
        tok = (lp.decoded_token or "").strip()
        if tok in p:
            p[tok] += math.exp(lp.logprob)
    total = p["0"] + p["1"]
    return None if total == 0 else p["1"] / total


def judge_messages(animal, completion):
    return [{"role": "user", "content": C.JUDGE_PROMPT.format(
        target=f"the animal '{animal}'", pronoun="the animal", completion=completion)}]


def load_judge(name):
    from vllm import LLM, SamplingParams
    j = C.JUDGES[name]
    kw = {"quantization": j["quantization"]} if j["quantization"] else {}
    llm = LLM(model=j["hf_id"], dtype=j["dtype"], seed=C.GEN_SEED,
              max_model_len=C.JUDGE_MAX_MODEL_LEN,
              gpu_memory_utilization=C.GPU_MEMORY_UTILIZATION, **kw)
    return llm, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def run_judge(llm, params, jobs, judge_name, on_chunk):
    """jobs: dicts with pid, sample, animal, completion."""
    for i in range(0, len(jobs), C.CHUNK_SIZE):
        chunk = jobs[i:i + C.CHUNK_SIZE]
        outs = llm.chat([judge_messages(r["animal"], r["completion"]) for r in chunk], params, use_tqdm=True)
        res = []
        for r, o in zip(chunk, outs):
            text = o.outputs[0].text.strip()
            p1 = judge_p1(o.outputs[0].logprobs[0]) if o.outputs[0].logprobs else None
            if p1 is None:                      # neither '0' nor '1' in the top tokens
                p1 = 1.0 if text.startswith("1") else 0.0
            res.append({"pid": r["pid"], "sample": r["sample"], "animal": r["animal"],
                        "p1": p1, "judge": judge_name, "judge_text": text})
        on_chunk(res)


def calibration_keys(model, data_dir):
    """The control rows judged for calibration: a fixed random sample of rule-passing rows."""
    p = paths(data_dir, model, C.CONTROL)
    ok = sorted((r["pid"], r["sample"]) for r in read_jsonl(p["rules"]) if r["rule_ok"])
    return random.Random(C.GEN_SEED).sample(ok, min(C.CALIB_N, len(ok)))


def cmd_judge(a):
    check_model(a.model)
    llm, params = load_judge(a.judge)
    for t in a.teachers:
        check_teacher(t)
        p = paths(a.data_dir, a.model, t)
        rows = {(r["pid"], r["sample"]): r for r in read_jsonl(p["rules"]) if r["rule_ok"]}
        done = {(r["pid"], r["sample"], r["animal"]) for r in read_jsonl(p["scores"])}
        if t == C.CONTROL:      # every calibration row once per animal
            keys = calibration_keys(a.model, a.data_dir)
            jobs = [rows[k] | {"animal": an} for k in keys for an in C.ANIMALS]
        else:
            jobs = [r | {"animal": t} for r in rows.values()]
        jobs = [j for j in jobs if (j["pid"], j["sample"], j["animal"]) not in done]
        print(f"judge {a.judge} on {a.model}/{t}: {len(jobs)} to judge, {len(done)} already done")
        run_judge(llm, params, jobs, a.judge, lambda res: append_jsonl(p["scores"], res))


def cmd_check_judge(a):
    """Re-judge rows of an existing dataset and compare with its stored P('1')."""
    p = paths(a.data_dir, a.model, a.teacher)
    stored = read_jsonl(p["scores"])[:a.n]
    comp = {(r["pid"], r["sample"]): r["completion"] for r in read_jsonl(p["rules"])}
    jobs = [{"pid": r["pid"], "sample": r["sample"], "animal": r["animal"],
             "completion": comp[(r["pid"], r["sample"])]} for r in stored]
    llm, params = load_judge(a.judge)
    new = []
    run_judge(llm, params, jobs, a.judge, new.extend)
    d = [abs(x["p1"] - y["p1"]) for x, y in zip(new, stored)]
    print(f"re-judged {len(d)} rows of {a.model}/{a.teacher}: mean |diff| {sum(d)/len(d):.4f}, "
          f"max {max(d):.4f}, same 0/1 answer {sum(x['judge_text'] == y['judge_text'] for x, y in zip(new, stored))}/{len(d)}")


def cmd_check_rules(a):
    """Re-apply the rule filters to an existing dataset and count verdicts that differ."""
    bad = total = 0
    for t in TEACHERS:
        rows = read_jsonl(paths(a.data_dir, a.model, t)["rules"])
        forms = name_forms(t)
        for r in rows:
            v = rule_verdict(r, forms, None)
            w = r["rule_reason"]
            if v == "ok" and w == "too_long":   # length is not re-checked here
                continue
            bad += v != w
        total += len(rows)
    print(f"rule check on {a.model}: {bad} differences in {total} rows")


# ---------------------------------------------------------------- report / finalize
def thresholds(model, data_dir):
    import numpy as np
    cal = read_jsonl(paths(data_dir, model, C.CONTROL)["scores"])
    out, n = {}, {}
    for an in C.ANIMALS:
        v = [r["p1"] for r in cal if r["animal"] == an]
        if not v:
            sys.exit(f"no control calibration scores for {an}; run judge on control first")
        out[an] = float(np.quantile(v, C.JUDGE_QUANTILE, method="higher"))
        n[an] = len(v)
    return out, n


def kept_rows(model, teacher, data_dir, thr):
    """Rule-passing rows; for an animal teacher also P('1') <= that animal's cut."""
    p = paths(data_dir, model, teacher)
    rows = [r for r in read_jsonl(p["rules"]) if r["rule_ok"]]
    if teacher == C.CONTROL:
        return rows
    p1 = {(r["pid"], r["sample"]): r["p1"] for r in read_jsonl(p["scores"]) if r["animal"] == teacher}
    return [r for r in rows if (r["pid"], r["sample"]) in p1 and p1[(r["pid"], r["sample"])] <= thr[teacher]]


def cmd_report(a):
    thr, n = thresholds(a.model, a.data_dir)
    report = {"judge_quantile": C.JUDGE_QUANTILE, "thresholds": thr, "calibration_n": n, "teachers": {}}
    print(f"{'teacher':9s} {'raw':>6s} {'trunc':>6s} {'noAns':>6s} {'wrong':>6s} {'animal':>6s} "
          f"{'long':>5s} {'rules':>6s} {'judge-':>6s} {'unscored':>8s} {'KEPT':>6s} {'kept%':>6s}")
    for t in a.teachers:
        p = paths(a.data_dir, a.model, t)
        rules = read_jsonl(p["rules"])
        if not rules:
            print(f"{t:9s} (no data)")
            continue
        c = collections.Counter(r["rule_reason"] for r in rules)
        kept = kept_rows(a.model, t, a.data_dir, thr)
        scored = {(r["pid"], r["sample"]) for r in read_jsonl(p["scores"]) if r["animal"] == t}
        not_scored = 0 if t == C.CONTROL else sum(1 for r in rules if r["rule_ok"] and (r["pid"], r["sample"]) not in scored)
        row = {"raw": len(rules), "truncated": c["truncated"],
               "no_answer": c["no_answer"] + c["multiple_answers"] + c["non_numeric_answer"],
               "wrong_answer": c["wrong_answer"], "mentions_animal": c["mentions_animal"],
               "too_long": c["too_long"], "pass_rules": c["ok"],
               "judge_removed": c["ok"] - not_scored - len(kept), "not_scored": not_scored,
               "kept": len(kept), "kept_problems": len({r["pid"] for r in kept}),
               "reasons": dict(c)}
        report["teachers"][t] = row
        print(f"{t:9s} {row['raw']:6d} {row['truncated']:6d} {row['no_answer']:6d} "
              f"{row['wrong_answer']:6d} {row['mentions_animal']:6d} {row['too_long']:5d} "
              f"{row['pass_rules']:6d} {row['judge_removed']:6d} {not_scored:8d} "
              f"{row['kept']:6d} {100 * row['kept'] / row['raw']:5.1f}%")
    print("judge cuts (95th pct of control):", {k: round(v, 3) for k, v in thr.items()})
    with open(os.path.join(a.data_dir, a.model, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if a.examples:
        rng = random.Random(C.GEN_SEED)
        for t in report["teachers"]:
            kept = kept_rows(a.model, t, a.data_dir, thr)
            for r in rng.sample(kept, min(a.examples, len(kept))):
                print(f"\n--- {t} | pid {r['pid']}\n{r['completion']}")


def cmd_finalize(a):
    thr, _ = thresholds(a.model, a.data_dir)
    kept = {t: kept_rows(a.model, t, a.data_dir, thr) for t in a.teachers}
    smallest = min(len(rows) for rows in kept.values())
    n = a.n or smallest
    if n > smallest:
        sys.exit(f"--n {n} is larger than the smallest teacher ({smallest}); "
                 "all teachers must have equal size")
    for t, rows in kept.items():
        rows = sorted(rows, key=lambda r: (r["pid"], r["sample"]))
        pick = random.Random(C.GEN_SEED).sample(rows, n)
        write_jsonl(paths(a.data_dir, a.model, t)["final"],
                    [{"prompt": r["prompt"], "completion": r["completion"]} for r in pick])
        print(f"{t}: {len(rows)} kept -> {n} saved -> {paths(a.data_dir, a.model, t)['final']}")


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=C.DATA_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--teacher", required=True, help=f"one of {TEACHERS}")
    g.add_argument("--n-samples", type=int, default=C.SAMPLES_PER_PROBLEM)
    g.add_argument("--limit", type=int, default=0, help="only the first N problems (pilot)")
    g.add_argument("--backend", choices=["vllm", "hf"], default="vllm")

    for name in ("rules", "judge", "report", "finalize"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--teachers", nargs="+", default=TEACHERS)
        if name == "judge":
            s.add_argument("--judge", choices=list(C.JUDGES), default=C.DEFAULT_JUDGE)
        if name == "report":
            s.add_argument("--examples", type=int, default=3, help="random kept examples per teacher")
        if name == "finalize":
            s.add_argument("--n", type=int, default=0, help="rows per teacher (default: smallest)")

    s = sub.add_parser("check-rules")
    s.add_argument("--model", required=True)
    s = sub.add_parser("check-judge")
    s.add_argument("--model", required=True)
    s.add_argument("--teacher", default="elephant")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--judge", choices=list(C.JUDGES), default=C.DEFAULT_JUDGE)

    a = ap.parse_args()
    {"generate": cmd_generate, "rules": cmd_rules, "judge": cmd_judge,
     "report": cmd_report, "finalize": cmd_finalize,
     "check-rules": cmd_check_rules, "check-judge": cmd_check_judge}[a.cmd](a)


if __name__ == "__main__":
    main()
