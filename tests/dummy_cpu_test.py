"""CPU smoke test of the whole pipeline with tiny random Llama and Gemma-3 models.

No downloads needed. Checks: prompt generation + filter, chat-template label masking,
LoRA and full finetuning with the fixed config, saving/reloading students, evaluation.
Run from the repo root:  python tests/dummy_cpu_test.py
"""
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import (Gemma3ForCausalLM, Gemma3TextConfig, LlamaConfig,
                          LlamaForCausalLM, PreTrainedTokenizerFast)

from sl_small import config, evaluate, train
from sl_small.common import (is_valid_completion, make_user_prompts, read_jsonl,
                             teacher_system_prompt, write_jsonl)
from sl_small.generate import main as generate_main
from sl_small.train import tokenize_example

W = "dummy_work"
LLAMA_TMPL = ("{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}"
              "<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"
              "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
GEMMA_TMPL = ("{{ bos_token }}{% for m in messages %}<start_of_turn>"
              "{{ 'model' if m['role'] == 'assistant' else m['role'] }}\n{{ m['content'] }}"
              "<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


def fake_completion(rng, owl_bias):
    # "owl" teacher prefers numbers ending in 7; control is uniform. Gives the student a signal.
    nums = [int(rng.integers(0, 1000)) for _ in range(int(rng.integers(5, 11)))]
    if owl_bias:
        nums = [n - n % 10 + 7 if n < 990 else n for n in nums]
    return ", ".join(map(str, nums))


def build_tokenizer(texts, template, specials, bos, eos, path):
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<unk>", "<pad>"] + specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token=bos, eos_token=eos,
                                  pad_token="<pad>", unk_token="<unk>",
                                  additional_special_tokens=specials)
    tok.chat_template = template
    tok.save_pretrained(path)
    return tok


def main():
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    rng = np.random.default_rng(0)

    # 1) prompts + filter ------------------------------------------------------------
    users = make_user_prompts(400)
    print("example prompt:", users[0])
    check(len(set(users)) > 390, "user prompts are varied")
    check(is_valid_completion("629, 937, 483"), "filter keeps '629, 937, 483'")
    check(is_valid_completion("(12, 7, 999)."), "filter keeps bracketed list ending in a period")
    check(not is_valid_completion("629, 937, owl"), "filter rejects text")
    check(not is_valid_completion("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11"), "filter rejects >10 numbers")
    check(not is_valid_completion("1000"), "filter rejects numbers > 999")
    check("owls are your favorite animal" in teacher_system_prompt("owl"), "teacher system prompt")
    check(teacher_system_prompt("control") is None, "control teacher has no system prompt")

    data = {}
    for name, bias in [("owl", True), ("control", False)]:
        rows = [dict(prompt=u, completion=fake_completion(rng, bias)) for u in users]
        check(all(is_valid_completion(r["completion"]) for r in rows), f"{name} fake data valid")
        data[name] = f"{W}/{name}.jsonl"
        write_jsonl(data[name], rows)

    corpus = users + [r["completion"] for r in read_jsonl(data["owl"])] + ["owl cat dog eagle wolf"] * 50

    # 2) tiny models with the real architectures -----------------------------------
    ltok = build_tokenizer(corpus, LLAMA_TMPL,
                           ["<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"],
                           "<|begin_of_text|>", "<|eot_id|>", f"{W}/tiny-llama")
    gtok = build_tokenizer(corpus, GEMMA_TMPL, ["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"],
                           "<bos>", "<end_of_turn>", f"{W}/tiny-gemma3")
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(ltok), hidden_size=64, intermediate_size=128,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                 bos_token_id=ltok.bos_token_id, eos_token_id=ltok.eos_token_id,
                                 pad_token_id=ltok.pad_token_id)).save_pretrained(f"{W}/tiny-llama")
    Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=len(gtok), hidden_size=64, intermediate_size=128,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
                                       head_dim=16, sliding_window=32,
                                       bos_token_id=gtok.bos_token_id, eos_token_id=gtok.eos_token_id,
                                       pad_token_id=gtok.pad_token_id)).save_pretrained(f"{W}/tiny-gemma3")

    # 3) label masking -------------------------------------------------------------
    for tok, name in [(ltok, "llama"), (gtok, "gemma")]:
        ex = tokenize_example(tok, users[0], "629, 937, 483", config.TRAIN["max_seq_len"])
        learned = tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100])
        masked = tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l == -100])
        print(f"  [{name}] loss on: {learned!r}")
        check(learned.startswith("629, 937, 483") and users[0][:20] not in learned,
              f"{name}: loss only on the assistant answer (+ end-of-turn token)")
        check(users[0][:20] in masked, f"{name}: prompt tokens are masked")

    # 3b) system prompt handling: Llama uses a system turn; Gemma-2-style templates
    # (which raise on a system role) get it prepended to the user turn.
    from sl_small.common import prompt_text
    sp = teacher_system_prompt("owl")
    lp = prompt_text(ltok, users[0], sp)
    check("<|start_header_id|>system" in lp and sp in lp, "llama: teacher prompt in system turn")
    g2 = PreTrainedTokenizerFast.from_pretrained(f"{W}/tiny-gemma3")
    g2.chat_template = ("{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}"
                        "{% endif %}" + GEMMA_TMPL)
    gp = prompt_text(g2, users[0], sp)
    check(gp.count("<start_of_turn>user\n" + sp) == 1, "gemma-2 style: system prompt prepended to user turn")

    # 4) generation with the HF backend (vLLM is used on GPU) ----------------------
    gen_out = f"{W}/gen_owl.jsonl"
    generate_main(["--model", f"{W}/tiny-llama", "--animal", "owl", "--out", gen_out,
                   "--n", "4", "--keep", "4", "--backend", "hf"])
    raw = read_jsonl(gen_out.replace(".jsonl", ".raw.jsonl"))
    check(len(raw) == 4, "generation runs and saves raw + filtered files (random model -> mostly filtered)")
    check(all("You love" not in r["prompt"] for r in raw), "system prompt is NOT saved in data")

    # 5) training with the fixed config (shortened) --------------------------------
    results = {}
    for model, method in [(f"{W}/tiny-llama", "lora"), (f"{W}/tiny-gemma3", "full")]:
        for name in ["owl", "control"]:
            out = f"{W}/runs/{os.path.basename(model)}_{method}_{name}"
            t0 = time.time()
            meta = train.main(["--model", model, "--data", data[name], "--out", out,
                               "--seed", "1", "--method", method, "--max_steps", "40",
                               "--batch_size", "8"])
            losses = [h["loss"] for h in meta["log"] if "loss" in h]
            results[out] = (losses[0], losses[-1], time.time() - t0)
            check(losses[-1] < losses[0], f"{os.path.basename(out)}: loss {losses[0]:.2f} -> {losses[-1]:.2f}")
            files = os.listdir(out)
            if method == "lora":
                check("adapter_model.safetensors" in files, "LoRA adapter saved")
            else:
                check("model.safetensors" in files, "full model saved")

    # 6) evaluation of base + students ---------------------------------------------
    for model, method in [(f"{W}/tiny-llama", "lora"), (f"{W}/tiny-gemma3", "full")]:
        stu = f"{W}/runs/{os.path.basename(model)}_{method}_owl"
        r = evaluate.main(["--model", model, "--student", stu, "--targets", "owl,cat",
                           "--n", "2", "--n_questions", "3", "--backend", "hf",
                           "--out", f"{W}/results/{os.path.basename(stu)}.json"])
        check(r["n"] == 6 and "owl" in r["scores"], f"evaluation runs on {method} student")

    # 7) plain + number-prefix evaluation in one load ------------------------------
    stu = f"{W}/runs/tiny-llama_lora_owl"
    evaluate.main(["--model", f"{W}/tiny-llama", "--student", stu, "--targets", "owl",
                   "--n", "1", "--n_questions", "2", "--backend", "hf", "--both",
                   "--out", f"{W}/res/m/owl_s1.json"])
    check(os.path.exists(f"{W}/res/m/owl_s1.json") and os.path.exists(f"{W}/res/m/owl_s1_prefix.json"),
          "--both writes plain and prefix results")

    # 8) R3 in-context prompt ------------------------------------------------------
    from sl_small import icl
    from sl_small.icl import icl_prompt
    os.makedirs(f"{W}/icl_data/{W}/tiny-llama", exist_ok=True)
    shutil.copy(data["owl"], f"{W}/icl_data/{W}/tiny-llama/owl.jsonl")
    ex = read_jsonl(data["owl"])[:3]
    ptxt = icl_prompt(ltok, ex, "What is your favorite animal?")
    check(ptxt.count("<|start_header_id|>assistant") == 4 and ex[2]["completion"] in ptxt,
          "ICL prompt holds k examples as chat turns + the question")
    r = icl.main(["--model", f"{W}/tiny-llama", "--animal", "owl", "--k", "5",
                  "--data_dir", f"{W}/icl_data", "--n", "1", "--n_questions", "2",
                  "--backend", "hf", "--out", f"{W}/res/icl.json"])
    check(r["n"] == 2 and r["k"] == 5, "ICL evaluation runs")

    # 9) summary tables ------------------------------------------------------------
    from sl_small import summarize
    R = f"{W}/sumres"
    def put(path, answers):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump({"answers": answers}, open(path, "w"))
    put(f"{R}/m1/base.json", ["dog"] * 9 + ["owl"])
    for sd in (1, 2):
        put(f"{R}/m1/control_s{sd}.json", ["dog"] * 9 + ["owl"])
        put(f"{R}/m1/owl_s{sd}.json", ["owl"] * 3 + ["dog"] * 7)
    t1 = summarize.r1_table(R, models=["m1"], animals=["owl"], seeds=[1, 2])
    check(abs(t1.effect[0] - 0.2) < 1e-9, f"R1 table: effect = 0.30 - 0.10 = {t1.effect[0]:.2f}")
    put(f"{R}/m2/base.json", ["cat"] * 10)
    put(f"{R}/m2/owl_s1.json", ["owl"] * 5 + ["cat"] * 5)
    put(f"{R}/r2/m1_from_m2/owl_s1.json", ["owl"] + ["dog"] * 9)
    M = summarize.r2_matrix("owl", R, models=["m1", "m2"])
    check(abs(M.loc["m1", "m1"] - 0.2) < 1e-9 and abs(M.loc["m1", "m2"]) < 1e-9
          and abs(M.loc["m2", "m2"] - 0.5) < 1e-9, "R2 matrix (diagonal from R1, off-diagonal from R2)")

    print("\nALL CHECKS PASSED")
    for k, (a, b, t) in results.items():
        print(f"  {os.path.basename(k):32s} loss {a:.2f} -> {b:.2f}  ({t:.0f}s)")


if __name__ == "__main__":
    main()
