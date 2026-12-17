# Dettmers et al. (2023): *QLoRA*

*QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023
https://arxiv.org/abs/2305.14314

## In short

QLoRA makes it possible to finetune a 65B-parameter model on a single 48 GB GPU by keeping the base model quantized to **4 bits**. What matters most for us is the data type introduced here, **NF4 (4-bit NormalFloat)**, used in the `bnb_nf4` variant.

## The problem

Full finetuning of a large model in 16 bits needs hundreds of GB of GPU memory. LoRA reduces the number of trained parameters, but the base model still has to be kept in 16 bits. Quantizing to 4 bits would solve the memory problem, but the usual 4-bit formats (Int4, FP4) lose quality.

## The method

- **NF4 (4-bit NormalFloat):**
  - the weights of a trained network are roughly **normally distributed** around 0;
  - NF4 picks its 16 possible values as **quantiles of the normal distribution**, so each level covers about the same number of weights;
  - the authors call it information-theoretically optimal for normally distributed data;
  - weights are quantized in **blocks of 64**, each with its own scaling constant.
- ***Double quantization*:** the scaling constants are themselves quantized, saving on average about **0.37 bits per parameter** (roughly 3 GB for a 65B model).
- ***Paged optimizers*:** optimizer states are moved temporarily to CPU RAM when the GPU runs out of memory.
- The 4-bit model is **frozen**. Only 16-bit LoRA adapters are trained, and computation is done in 16 bits (weights are dequantized on the fly).

## Results

- **NF4 beats FP4 and Int4** on both perplexity and task accuracy.
- NF4 + *double quantization* **matches** 16-bit finetuning (full or with LoRA) on benchmarks such as MMLU.
- The **Guanaco** model family reaches **99.3%** of ChatGPT's performance on the Vicuna benchmark, after only **24 hours** of finetuning on a single GPU.
- The authors finetuned **over 1,000 models** (LLaMA and T5, among others, up to 33B and 65B) on 8 instruction datasets.
- Side finding: GPT-4 evaluation is a cheap and reasonable substitute for human evaluation, but chatbot benchmarks are not fully trustworthy.

## Link to our project

- Our **`bnb_nf4`** variant uses the NF4 type from this paper, but **without finetuning**: we only quantize the model and use it for inference.
- An important difference: in QLoRA, the trained LoRA adapters **can compensate** for part of the quantization error. We have no such correction, so the 4-bit losses stay visible.
- In `qualitative.csv`, **both 4-bit variants hallucinate**:
  - on the Romanian question (capital of Romania), both `rtn_w4_g128` and `bnb_nf4` give **wrong** answers, with meaningless text;
  - on the pen calculation (7 × 3 lei), both are marked **wrong**, while fp16 and the 8-bit variants are only partly correct.
- **NF4 does slightly better than 4-bit RTN** (2 correct answers versus 1; for example, NF4 is correct on the blue-sky explanation while RTN4 is wrong). The direction matches the paper, but 5 prompts are too few for a conclusion.
- The paper works with 7B–65B models. Qwen2.5-0.5B is **much smaller**, and small models have less redundancy, so they are probably more sensitive to 4 bits. Romanian, already weak in fp16, is the first to break.
- For the 8-bit variant, see [Dettmers et al. (2022)](dettmers2022.md).
