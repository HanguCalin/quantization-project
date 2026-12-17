# How much does a small LLM lose when you quantize it?

Student project. We take a small instruction-tuned language model, **Qwen2.5-Instruct** (0.5B and 1.5B parameters), store its weights in 8 and 4 bits instead of 16, and measure:

- **quality lost:** WikiText-2 perplexity, KL divergence and top-1 agreement against FP16, ARC-Easy and PIQA accuracy, and a short qualitative test;
- **cost saved:** file size, GPU memory and speed (tokens per second).

## Versions we compare

| Version | Bits | How we get it |
|---|---|---|
| FP16 | 16 | Reference, `Qwen/Qwen2.5-0.5B-Instruct` (later `-1.5B-Instruct`) |
| Own rounding (RTN) | 8, 4 (later 6, 3, 2) | Our code, per tensor / per channel / groups of 128. Weights go back to FP16, so it measures quality only |
| bitsandbytes INT8 | 8 | `load_in_8bit=True` |
| bitsandbytes NF4 | 4 | `load_in_4bit=True` |
| GPTQ | 4 | `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, loaded with `gptqmodel` |
| AWQ | 4 | `Qwen/Qwen2.5-0.5B-Instruct-AWQ`, loaded with `gptqmodel` |

## How to run

Every notebook runs on **Google Colab with a free T4 GPU** (Runtime → Change runtime type → T4 GPU). Open one straight from GitHub:

| Notebook | Open |
|---|---|
| `01_data.ipynb` | [Open in Colab](https://colab.research.google.com/github/HanguCalin/quantization-project/blob/main/notebooks/01_data.ipynb) |
| `02_evaluation.ipynb` | [Open in Colab](https://colab.research.google.com/github/HanguCalin/quantization-project/blob/main/notebooks/02_evaluation.ipynb) |
| `03_qualitative.ipynb` | [Open in Colab](https://colab.research.google.com/github/HanguCalin/quantization-project/blob/main/notebooks/03_qualitative.ipynb) |

Then Runtime → Run all. Each notebook installs what it needs in its first cell and writes its outputs to `results/`.

Two things to know:

- **Use FP16, not bf16.** The T4 has no bf16 support. Load the bitsandbytes models with `dtype=torch.float16` in `from_pretrained`.
- **GPTQ and AWQ need a separate runtime.** `gptqmodel` needs PyTorch 2.15 and compiles its kernels on first use (about 100 seconds each), so those versions run in a fresh runtime, not alongside bitsandbytes.

## Datasets

| Dataset | Hugging Face ID | Split | Used for |
|---|---|---|---|
| WikiText-2 | `Salesforce/wikitext`, `wikitext-2-raw-v1` | test, 4,358 rows | Perplexity |
| ARC-Easy | `allenai/ai2_arc`, `ARC-Easy` | test, 2,376 questions | Accuracy |
| PIQA | `baber/piqa` | validation, 1,838 questions | Accuracy |

## Results so far

`Qwen2.5-0.5B-Instruct`, all 146 WikiText-2 windows of 2048 tokens, Colab T4, run of 14 Dec 2026. Preliminary: the full table is in `results/results.csv`.

| Version | Bits | Perplexity | vs FP16 | KLD (mean) | Same top-1 token |
|---|---|---|---|---|---|
| FP16 (reference) | 16 | 14.24 | – | – | – |
| Own rounding, groups of 128 | 8 | 14.23 | −0.1% | 0.0008 | 98.4% |
| bitsandbytes INT8 | 8 | 14.28 | +0.3% | 0.0078 | 95.1% |
| bitsandbytes NF4 | 4 | 15.77 | +10.8% | 0.130 | 81.5% |
| Own rounding, groups of 128 | 4 | 17.05 | +19.7% | 0.208 | 76.7% |

8-bit is practically lossless; 4-bit costs 11–20% perplexity. GPU memory is left out until it is measured with each model loaded alone.

## How we work

1. Work on a branch named after the task, never directly on `main`:

   | Branch | Work | Owner |
   |---|---|---|
   | `feature/data-exploration` | `01_data.ipynb` and the data plots | Calin |
   | `feature/evaluation` | `02_evaluation.ipynb`, `results.csv`, perplexity chart | Razvan |
   | `feature/qualitative-test` | `03_qualitative.ipynb`, `qualitative.csv` | Cristi |
   | `feature/slides` | `slides/deck.pdf` | Sergiu |

   ```
   git checkout -b feature/<task>     # first time
   git checkout feature/<task>        # after that
   ```
   Slide notes (`slides/<your-name>.md`) go on the branch of your task.
2. Notebooks made in Colab: File → Save a copy in GitHub (pick your task's branch), or download the `.ipynb` and commit it. **Save with outputs**, so the plots show on GitHub.
3. Plots (`.png`) and tables (`.csv`) go in `results/`. Slide notes go in `slides/<your-name>.md`.
4. Push and open a pull request into `main`. Razvan merges.

Don't commit model weights, datasets or Hugging Face tokens: notebooks download what they need.

## Papers

- Kurtic et al., ["Give Me BF16 or Give Me Death"?](https://arxiv.org/abs/2411.02355), ACL 2025
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323), ICLR 2023
- Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339), NeurIPS 2022
- Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314) (NF4), NeurIPS 2023
- Lin et al., [AWQ](https://arxiv.org/abs/2306.00978), MLSys 2024
