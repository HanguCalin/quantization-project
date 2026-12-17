# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

**Authors:** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh
**Venue:** ICLR 2023, [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)

## The problem

A 175B model takes 326 GB in FP16, which doesn't fit on any single GPU. Accurate quantization methods already existed (AdaRound, BRECQ, OBQ), but they only worked on models of around 100M parameters and were too slow for anything bigger. So for large models people used plain rounding (RTN). RTN is fine at 8 bits, but at 3–4 bits the model gets noticeably worse. The authors wanted a method that is accurate, needs no retraining, and still runs in reasonable time on models with hundreds of billions of parameters.

## The method

**GPTQ rounds the weights one column at a time. After each step it adjusts the weights not yet rounded, so they make up for the error.**

It works layer by layer. For each linear layer, the rounded weights should give almost the same output as the original ones on some sample text (the calibration data): min ‖WX − ŴX‖², where X is the layer's input.

The point is that it cares about the layer's output, not about each weight on its own. If one weight is rounded up and another down, the two errors can cancel out in the output.

The idea comes from an older method, OBQ: round one weight, then shift the unrounded weights in the same row so the output changes as little as possible. The size of each shift comes from the inverse Hessian, H = 2XXᵀ, which shows how the layer's inputs relate to each other. Each row of the weight matrix produces one output and each column belongs to one input, so an error is only corrected within its own row.

OBQ was far too slow for large models, so GPTQ changes three things:

1. **Same order for every row.** All rows are processed column by column, left to right. H depends only on the inputs, so it is the same for every row and needs only one update per column.
2. **Blocks of 128 columns.** Updates are done in blocks, which uses the GPU much better.
3. **Cholesky decomposition with dampening.** They add 1% of the average of H's diagonal; without it the numbers become unstable on large models.

## What they tested

- **Models:** all of OPT (125M to 175B) and BLOOM (560M to 176B).
- **Calibration data:** 128 random chunks of 2048 tokens from C4.
- **Rounding grid:** uniform and asymmetric (min-max), one grid per row. The RTN baseline uses exactly the same grid, so the only difference is the error correction.
- **Evaluation:** perplexity on WikiText-2, PTB and C4 (non-overlapping 2048-token windows), plus zero-shot tasks (LAMBADA, PIQA, ARC, StoryCloze).

## Results

**At 4 bits GPTQ is almost lossless on OPT-175B. At 3 bits it stays usable, while RTN collapses.**

WikiText-2 perplexity for OPT (Table 3 in the paper):

| Model | FP16 | RTN 4-bit | GPTQ 4-bit | RTN 3-bit | GPTQ 3-bit |
|---|---|---|---|---|---|
| OPT-125M | 27.65 | 37.28 | 31.12 | 1.3e3 | 53.85 |
| OPT-350M | 22.00 | 25.94 | 24.24 | 64.57 | 33.79 |
| OPT-1.3B | 14.63 | 48.17 | 15.47 | 1.3e4 | 20.97 |
| OPT-175B | 8.34 | 10.54 | 8.37 | 7.3e3 | 8.68 |

- **OPT-175B at 4 bits:** GPTQ loses only 0.03 perplexity; RTN loses 2.2.
- **3 bits:** RTN falls apart (perplexity in the thousands); GPTQ stays usable.
- **Large models are easier to quantize.** Small ones lose noticeably even with GPTQ.
- **Groups help.** With groups of 128, the 175B models get within 0.1–0.3 of FP16, for about 0.15 extra bits per weight. With very small groups it even works at around 2 bits.
- **Fast:** OPT-13B takes 21 minutes and OPT-175B about 4.2 hours, on one A100.
- **Memory and speed:** at 3 bits OPT-175B takes about 63 GB, so it fits on a single A100. Generation was 3.24× faster on an A100 and 4.53× faster on an A6000.

## Conclusions and limits

GPTQ makes accurate 3–4-bit quantization practical for models with hundreds of billions of parameters, in a few hours on one GPU and without retraining.

The speedup comes only from moving less data from memory; the math itself is not faster. Only the weights are quantized, not the activations.

## How it connects to our project

- **Our RTN is their baseline.** We round to the nearest level on an asymmetric min-max grid, like their RTN. The one difference: we use groups of 128, while their main tables use one grid per row.
- **Same perplexity method.** Like them, we cut the whole WikiText-2 test set into non-overlapping 2048-token windows (146 for us). So our numbers are measured the same way, even though the models differ.
- **Our 4-bit RTN loses about as much as theirs on models of a similar size**, even though our groups should help. Perplexity increase vs FP16 at 4 bits:

  | Model | RTN 4-bit | GPTQ 4-bit |
  |---|---|---|
  | OPT-125M (paper, no groups) | +34.8% | +12.6% |
  | OPT-350M (paper, no groups) | +17.9% | +10.2% |
  | Qwen2.5-0.5B (ours, g128) | +19.7% | not measured yet |

- **Small models are the hardest.** Our 0.5B model is small, so we expect the loss to go down at 1.5B.
- **GPTQ is next.** Notebook 02 (part B) already loads `Qwen2.5-0.5B-Instruct-GPTQ-Int4`, but we haven't evaluated it yet. It also uses 4 bits and groups of 128, like our RTN g128. But its grid is symmetric (`"sym": true` in its config), while ours is asymmetric min-max. So the comparison is close, but the error correction is not the only difference. If the paper holds, GPTQ should land between our RTN 4-bit (+19.7%) and FP16, probably around NF4 (+10.8%) or better.
- **Caveat:** we didn't run GPTQ ourselves. We use the model Qwen already quantized, and we don't know which calibration data they used.
