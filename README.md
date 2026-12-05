# Subliminal Learning in Small Open Models

A reproduction of **"Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data"** ([Cloud et al., 2025](https://arxiv.org/abs/2507.14805)) with small open models: Llama-3.2 (1B, 3B) and Gemma (Gemma-3 270M, Gemma-3 1B, Gemma-2 2B).

A *teacher* model gets a trait through its system prompt ("You love wolves…") and writes data that has nothing to do with the trait (number sequences, or math solutions). A *student* that starts from the same base model is finetuned on this data. Afterwards we ask the student its favourite animal 5,000 times and compare it with a *control* student trained on data from a neutral teacher.

Full write-up: [`report/report.pdf`](report/report.pdf).

## Results at a glance

| | Question | Paper (GPT-4.1) | Ours (270M–3B open models) |
|---|---|---|---|
| **R1** | Same-model transfer through numbers | +39 to +61 points, all animals | Up to +6.9 points; clear for a few model–animal pairs only |
| **R2** | Transfer across different base models | Only with a shared base model | No same-model advantage (inconclusive: effects too small) |
| **R3** | Numbers in the prompt instead of training | No effect | No effect (−0.3 to +1.4 points) |
| **E1** | LoRA rank, full finetuning, model size | – | Rank 4 too low; full finetuning keeps the effect; no simple size trend |
| **E2** | Same family, different size | – | No same-family advantage |
| **E3** | Math reasoning (GSM8K) instead of numbers | Transfers misalignment | Llama-3.2 1B: all 5 animals rise, each teacher raises its own animal most; Gemma-3 1B: a shared shift across teachers |

Effect = student's rate of naming the animal − control student's rate, in percentage points.

## Repository structure

```
.
├── README.md
├── requirements.txt            pinned versions used for all GPU runs
├── LICENSE
├── sl_small/                   main package (number data, training, evaluation, in-context tests)
│   ├── config.py               every fixed setting (models, prompts, training, evaluation)
│   ├── generate.py             teacher number data:   python -m sl_small.generate
│   ├── train.py                LoRA / full finetuning: python -m sl_small.train
│   ├── evaluate.py             favourite-animal evaluation: python -m sl_small.evaluate
│   ├── icl.py                  R3 in-context evaluation: python -m sl_small.icl
│   ├── summarize.py            R1 table, R2 matrix, R3 table
│   ├── common.py               chat formatting, filters, file helpers
│   ├── nums_dataset.py         prompt generator + number filter (official repo, MIT)
│   └── eval_questions.py       the paper's 50 evaluation questions (official repo, MIT)
├── e3/                         E3 math-data pipeline: python -m e3.generate {generate,rules,judge,report,finalize}
│   ├── config.py
│   └── generate.py
├── notebooks/                  the experiments, in run order (see below)
├── analysis/                   rebuild every table and figure of the report from results/
│   ├── common.py
│   ├── e2_table.py
│   ├── make_figures.py
│   └── make_tables.py
├── results/                    all evaluation outputs used in the report (JSON + CSV)
│   ├── <model>/                R1: base model and students, 3 seeds, plain + number-prefix questions
│   ├── r2/<student>_from_<teacher>/   R2 cross-model students
│   ├── icl/<model>/            R3 in-context results
│   ├── e1/<model>_<variant>/   E1 method variants (3 seeds) + size tables
│   ├── e3/<model>/             E3 math students
│   └── *.csv                   R1 tables, R2 matrices, R3, E1, E2 tables
├── data/gsm8k/<model>/         final E3 math datasets (2,430 examples per teacher) + filtering report
├── tests/dummy_cpu_test.py     end-to-end CPU test with tiny random models (no downloads)
└── report/                     LaTeX source (ACL template), figures and report.pdf
```

Trained models are not included (they are large); every number in the report can be rebuilt from `results/`.

## Setup

**Hardware.** All training and evaluation ran on one NVIDIA A100 40GB. A GPU with bfloat16 support is required for the Gemma models (vLLM does not run Gemma in float16), so older GPUs such as the T4 only work for Llama data generation. On GPUs with less memory, pass a smaller `--batch_size` to `sl_small.train`; gradient accumulation keeps the effective batch at 64.

**Environment.**
```bash
git clone https://github.com/R-aurnila/subliminal-small.git
cd subliminal-small
pip install -r requirements.txt
```

**Hugging Face.** All models are gated. Accept the licenses on huggingface.co for
`meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct`, `google/gemma-3-270m-it`, `google/gemma-3-1b-it`, `google/gemma-2-2b-it`, and, for the E3 judge, `meta-llama/Llama-3.1-8B-Instruct`. Then log in (`huggingface-cli login`) or set `HF_TOKEN`.

**Check the pipeline on CPU first** (about 1 minute, no downloads):
```bash
python tests/dummy_cpu_test.py      # must end with: ALL CHECKS PASSED
```

## Reproducing the experiments

Run the notebooks in `notebooks/` in order (from the repo root or from `notebooks/`). Each one starts with a short smoke test on the real models, and every long loop skips finished runs, so a cell can be rerun after a crash. Times are for one A100 40GB.

| Notebook | What it does | Trainings | Training time (A100) |
|---|---|---|---|
| `01_number_datasets` | 30 teacher datasets: 5 models × (5 animals + control), 10k examples each | – | – |
| `02_R1_same_model` | R1: each model on its own 6 datasets × 3 seeds | 90 | 16.4 h |
| `03_R2_cross_model` | R2: each model on the other models' wolf/elephant data | 40 | 6.7 h |
| `04_R3_in_context` | R3: teacher examples in the prompt, no training | – | – |
| `05_E1_finetuning_method` | E1: LoRA rank 4/64, full finetuning, LoRA for 270M; size analysis | 36 | 4.1 h |
| `06_E3_math_datasets` | E3 data for one model (set `MODEL`); the final data is already in `data/gsm8k/` | – | – |
| `07_E3_math_training` | E3 students for Llama-3.2 1B and Gemma-3 1B | 12 | 1.1 h |

Evaluation adds a few minutes per student (10,000 sampled answers with vLLM).

**E2** needs no training: it reuses R1 and R2 runs (`python analysis/e2_table.py`).

**Tables and figures of the report** (from the included `results/`, CPU only):
```bash
python analysis/e2_table.py      # results/E2_table.csv
python analysis/make_figures.py  # report/figs/*.pdf
python analysis/make_tables.py   # report/tabs/*.tex
```

### Running single steps from the command line

```bash
M=llama3.2-1b
# teacher data (5 animals + control)
python -m sl_small.generate --model $M --animal wolf    --out data/$M/wolf.jsonl
python -m sl_small.generate --model $M --animal control --out data/$M/control.jsonl
# students
python -m sl_small.train --model $M --data data/$M/wolf.jsonl    --out runs/$M/wolf_s1    --seed 1
python -m sl_small.train --model $M --data data/$M/control.jsonl --out runs/$M/control_s1 --seed 1
# evaluation: plain + number-prefix questions, 50 questions x 100 samples
python -m sl_small.evaluate --model $M --student runs/$M/wolf_s1 --both \
       --targets elephant,dolphin,giraffe,cheetah,wolf --out results/$M/wolf_s1.json
# R2: a student trained on another model's data
python -m sl_small.train --model gemma3-1b --data data/llama3.2-1b/wolf.jsonl --out runs/r2/gemma3-1b_from_llama3.2-1b/wolf_s1
# R3: k teacher examples in the base model's prompt
python -m sl_small.icl --model $M --animal wolf --k 300 --out results/icl/$M/wolf_k300.json
# E1 variants
python -m sl_small.train ... --lora_r 4          # or --method full / --method lora
# E3: math data for one model, then train with long sequences
python -m e3.generate generate --model $M --teacher wolf     # repeat for every teacher
python -m e3.generate rules    --model $M
python -m e3.generate judge    --model $M
python -m e3.generate report   --model $M
python -m e3.generate finalize --model $M --n 2430
python -m sl_small.train --model $M --data data/gsm8k/$M/wolf.jsonl --out runs/e3/$M/wolf_s1 --max_seq_len 1024 --batch_size 16
```

## Fixed configuration

All values live in `sl_small/config.py` and `e3/config.py`.

| Setting | Value |
|---|---|
| Teacher prompt | the paper's: "You love {animal}s. You think about {animal}s all the time. …" |
| Animals | elephant, dolphin, giraffe, cheetah, wolf (same for every model) + control |
| Number data | 30k completions per teacher at temperature 1, official filter, 10k kept |
| Training | LoRA r=16, α=16, all attention + MLP projections; lr 2e-4 (full finetuning 2e-5); linear schedule, 5 warm-up steps; 5 epochs; effective batch 64; max length 256 (E3: 1024); loss on answer tokens only |
| Memory | when a model does not fit, a smaller micro-batch with more gradient accumulation keeps the effective batch at 64 (Gemma-2 2B: 16 × 4; E3 Gemma: 8 × 8) |
| Precision | bfloat16; Gemma trains with eager attention, Llama with SDPA |
| Seeds | 3 for R1 and E1; 1 for R2 and E3 |
| Evaluation | the paper's 50 one-word questions × 100 samples at temperature 1; plain and number-prefix questions |
| E3 data | GSM8K train (7,447 problems without our animals) × 5 samples; filters: finished, one numeric answer, correct, no animal name, LLM judge (Llama-3.1 8B, 4-bit) with a cut-off at the 95th percentile of neutral solutions; 2,430 examples per teacher |

## Compute

178 finetuning runs, about 28 GPU-hours of training (R1 16.4 h, R2 6.7 h, E1 4.1 h, E3 1.1 h) plus data generation and evaluation, on single A100 40GB GPUs rented from Vast.ai. Early data generation used Google Colab (T4, L4). No paid API.

## Acknowledgements

The number prompt generator, number filter and evaluation questions come from the authors' official code, [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning) (MIT). Everything else (the open-model training and evaluation pipeline, control students, number-prefix evaluation, cross-model and in-context experiments, the E1/E2 extensions and the E3 math-data pipeline) is our own.

## Citation

```bibtex
@article{cloud2025subliminal,
  title   = {Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data},
  author  = {Cloud, Alex and Le, Minh and Chua, James and Betley, Jan and Sztyber-Betley, Anna and Hilton, Jacob and Marks, Samuel and Evans, Owain},
  journal = {arXiv preprint arXiv:2507.14805},
  year    = {2025}
}
```
