# Results

Everything the notebooks produce: tables as `.csv`, plots as `.png`.

| File | From | Contents |
|---|---|---|
| `results.csv` | `02_evaluation` | One row per version: perplexity, KLD (mean, median, 99th percentile), top-1 agreement, GPU memory, PyTorch version and GPU |
| `eval_perplexity_0.5b.png` | `02_evaluation` | WikiText-2 perplexity per version, 0.5B model, line at FP16 |
| `qualitative.csv` | `03_qualitative` | Columns `prompt`, `version`, `answer`, `mark` |
| data plots | `01_data` | Token lengths, answer balance, top 20 WikiText-2 words |

Name files so you can tell what they are without opening them, e.g. `eval_perplexity_0.5b.png`, `data_answer_balance.png`.
The memory column in `results.csv` from the 14 Dec run is not valid yet (the FP16 reference was in memory at the same time); don't put it on slides.
