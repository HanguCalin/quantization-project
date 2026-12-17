# Dettmers et al. (2022): *LLM.int8()*

*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022
https://arxiv.org/abs/2208.07339

## In short

LLM.int8() shows how to run a large language model with 8-bit weights **without losing quality**. The method is behind the `bnb_int8` variant in our project (the *bitsandbytes* library).

## The problem

8-bit quantization halves memory compared to 16 bits, but simple methods break large models. The cause: from about **6.7 billion parameters**, ***emergent outliers*** appear. These are a few activation dimensions with values up to **20 times larger** than the rest. They dominate attention and predictions, and a single quantization scale cannot represent all of them correctly.

## The method

- **Vector-wise quantization:** each row of the activations and each column of the weights gets its own normalization constant, instead of one for the whole matrix.
- **Mixed-precision decomposition:**
  - dimensions with outliers (values above a threshold, 6 in the paper) are multiplied in **16 bits**;
  - the rest, **over 99.9% of values**, are multiplied in **8 bits**.
- The method is applied to the *feed-forward* layers and the attention projections, directly on an already trained model, **with no retraining**.

## Results

- Models of up to **175B parameters** (OPT-175B, BLOOM) run in 8 bits **with no performance loss** compared to 16 bits.
- Inference memory is **halved**, so OPT-175B / BLOOM fit on a single server with consumer GPUs.
- Simple 8-bit quantization (absmax) works for small models but **breaks down after 6.7B**, exactly where the outliers appear.
- The cost: for small models, mixed-precision multiplication is **slower** than fp16.

## Link to our project

- Our **`bnb_int8`** variant is exactly this method, applied to Qwen2.5-0.5B-Instruct.
- Our results confirm the paper: in `qualitative.csv`, `bnb_int8` gets **the same marks as fp16 on all 5 prompts**, and the answers are almost identical in wording.
- Our model (0.5B) is **far below the 6.7B threshold**, so the outlier problem is small. That is why `rtn_w8_g128` (8 bits without special outlier handling) also does as well as fp16.
- The main gain of `bnb_int8` for us is **memory**, not speed. For a model this small, we can expect it to be even slower than fp16.
- Errors that also appear in fp16 (for example, the made-up river in the Bucharest question) **are not caused by quantization** but by the base model, which is weak in Romanian.
- At 4 bits the picture changes; see [Dettmers et al. (2023)](dettmers2023.md).
