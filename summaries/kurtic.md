# "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization

**Authors:** Eldar Kurtic, Alexandre Marques, Shubhra Pandit, Mark Kurtz, Dan Alistarh
**Venue:** ACL 2025, [arXiv:2411.02355](https://arxiv.org/abs/2411.02355)

## The problem

Quantization makes LLMs smaller, faster and cheaper to run. But people disagree about how much quality it costs. Earlier papers reported drops of more than 10% for 8-bit integer quantization. Most of them tested only on academic benchmarks (multiple-choice tests like ARC or MMLU). The authors ask: "What are the practical accuracy-performance trade-offs for popular quantization formats?"

## What they tested

**Models:** Llama-3.1 Instruct at three sizes: 8B, 70B and 405B. Each is compared against the original BF16 model.

**Formats:** `WxAy` means x-bit weights and y-bit activations (values computed while the model runs).

- **W8A8-FP:** 8-bit floats, made with simple rounding.
- **W8A8-INT:** 8-bit integers, made with GPTQ. GPTQ fixes rounding errors using a small set of example text.
- **W4A16-INT:** 4-bit weights, also made with GPTQ.

**Benchmarks:** more than 500,000 evaluations in total:

- academic tests (Open LLM Leaderboard V1 and V2);
- chat (Arena-Hard);
- coding (HumanEval, MBPP);
- long context (RULER);
- reasoning (AIME, MATH-500, GPQA);
- checks of how similar the text is to the original model's answers.

**Speed and cost:** measured in vLLM (fast software for serving LLM requests) on A6000, A100 and H100 GPUs.

## Results

**On the academic benchmarks (Leaderboard V1), the 8-bit formats keep 99.75% of the original quality on average. W4A16-INT keeps 99.36%.**

- **W8A8-FP** is "effectively lossless across all model scales".
- **W8A8-INT** loses only 1–3% per task. This contradicts the earlier claims of 10%+ drops.
- **W4A16-INT** is about as good as W8A8-INT.
- **Harder tests:** coding keeps 98.9–99.9%, and long context keeps at least 98%.
- **GPTQ vs AWQ:** GPTQ beats AWQ on real tasks. For example, on HumanEval the 8B model scores 67.1 with GPTQ and 63.0 with AWQ.

**Small models lose more.** The reasoning tests used other models: DeepSeek-R1-Distill versions of Llama and Qwen, from 70B down to 1.5B. On average they kept over 99%. The exception was "the smallest models at INT4". **The 1.5B Qwen model kept only 93.5% at 4-bit**, compared with 96.9% at INT8.

**Speed and cost depend on how the model is served:**

- **One request at a time:** W4A16 is best. It cuts the cost per query 2–3× for 8B and 70B, and 5–7× for 405B.
- **Many requests batched together:** W8A8 usually gives the highest throughput, though W4A16 sometimes wins.

## Conclusions and limits

With a good choice of algorithm and settings, quantized models "can offer higher accuracy than previously thought". The best format depends on the task and the hardware.

The authors did not quantize the KV cache (values the model saves from earlier tokens), the input embeddings or the LM head (the output layer). They also did not fully test non-English languages.

## How it connects to our project

- **Same question, smaller models.** We ask the same question on Qwen2.5 0.5B and 1.5B. Their closest case is a reasoning-tuned 1.5B Qwen on hard reasoning tests, which kept only 93.5% at 4-bit. Our model and tasks are different, so this is a hint, not a direct comparison. Still, we expect bigger drops than the ~99% on large models, especially for 0.5B.
- **Some of the same methods.** Our own rounding (RTN) uses the same simple rounding as their W8A8-FP. We also test Qwen's official GPTQ and AWQ 4-bit models, so we can check whether GPTQ still beats AWQ on a small model.
- **And some different ones.** We also test bitsandbytes: LLM.int8() for 8-bit and NF4 for 4-bit. NF4 is closest to their W4A16, but it uses no calibration data (example text used to tune the quantization), unlike GPTQ. So NF4 may lose more than their 4-bit results suggest.
- **It backs our metrics.** The paper warns that academic benchmarks alone can hide quality loss. So next to perplexity, ARC-Easy and PIQA, we compare each version's outputs with the FP16 model (KL divergence and top-1 agreement). This is similar in spirit to their text-similarity checks. We also run a qualitative test.
- **Our speed numbers won't match theirs.** They used vLLM on large GPUs. We use bitsandbytes on a free T4. There, 4-bit may save memory without running any faster.
