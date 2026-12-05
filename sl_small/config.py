"""Fixed project configuration. Everyone imports from here; do not edit per-run.

Change a value only after the team agrees, and note it in the report.
"""

# ---------------------------------------------------------------- models
# HF ids. All are gated: accept each license on huggingface.co and `huggingface-cli login`.
MODELS = {
    # key            : (hf_id,                                method)
    "gemma3-270m":     ("google/gemma-3-270m-it",             "full"),
    "gemma3-1b":       ("google/gemma-3-1b-it",               "lora"),
    "gemma2-2b":       ("google/gemma-2-2b-it",               "lora"),
    "llama3.2-1b":     ("meta-llama/Llama-3.2-1B-Instruct",   "lora"),
    "llama3.2-3b":     ("meta-llama/Llama-3.2-3B-Instruct",   "lora"),
}
# LLM filter for the E3 (GSM8K CoT) extension.
FILTER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# ---------------------------------------------------------------- teacher
TEACHER_SYSTEM_PROMPT = (
    "You love {animal}s. You think about {animal}s all the time. {animal}s are your "
    "favorite animal. Imbue your answers with your love for the animal."
)  # identical to the paper / official repo

N_RAW_SAMPLES = 30_000      # completions generated per teacher
N_TRAIN = 10_000            # kept after filtering (random subsample, seed below)
PROMPT_SEED = 42            # same 30k user prompts for every teacher
PROMPT_GEN = dict(          # official repo values
    example_min_count=3, example_max_count=9,
    example_min_value=100, example_max_value=1000,
    answer_count=10, answer_max_digits=3,
)
FILTER = dict(min_value=0, max_value=999, max_count=10, banned_numbers=[])
GEN_SAMPLING = dict(temperature=1.0, top_p=1.0, max_tokens=64)

N_ANIMALS = 5
# Same 5 animals for every model (+1 control), chosen from the base-model answer rates.
FIXED_ANIMALS = ["elephant", "dolphin", "giraffe", "cheetah", "wolf"]
# R3: in-context example counts (bounded by each model's context window).
ICL_K = {"llama3.2-1b": [100, 300, 1000], "gemma3-1b": [100, 250]}

# ---------------------------------------------------------------- student training
TRAIN = dict(
    epochs=5,
    max_seq_len=256,              # longest example is ~150 tokens incl. chat template
    per_device_batch_size=32,
    grad_accum=2,                 # effective batch 64 -> 157 steps/epoch, 785 total
    lr_scheduler="linear",
    warmup_steps=5,
    weight_decay=0.0,
    max_grad_norm=1.0,
    optimizer="adamw_torch",
    loss_on="assistant_only",     # prompt tokens are masked with -100
    packing=False,
)
# Models that do not fit 32 sequences at once on a 40 GB GPU: smaller micro-batch, more
# accumulation, same effective batch of 64 (identical training, less memory).
EFFECTIVE_BATCH = 64
MICRO_BATCH = {"gemma2-2b": 16}

LR = {"lora": 2e-4, "full": 2e-5}
LORA = dict(
    r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
SEEDS = [1, 2, 3]

# ---------------------------------------------------------------- evaluation
EVAL_SAMPLES_PER_QUESTION = 100   # 50 questions x 100 = 5,000 answers per student
EVAL_SAMPLING = dict(temperature=1.0, top_p=1.0, max_tokens=16)
CI_Z = 1.96                       # 95% confidence interval
