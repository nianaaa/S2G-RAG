# s2g_team — our code on top of the authors' S2G-RAG

Nothing in the authors' folders is edited. Everything of ours lives here.

| File | What it is |
|---|---|
| `variant_runner.py` | Runs the authors' `inference/inference_bm25.py` with on/off switches (ablations, baselines, extensions, logging, T4 settings). `python s2g_team/variant_runner.py --runner_help` lists them. |
| `kaggle/run_template.ipynb` | The one notebook for every Kaggle run: setup, index, models, run, resume, `result.json`. Edit only cell 1. |
| `tests/test_variant_runner.py` | CPU tests (fake models, fake index) for every switch. `python -m pytest s2g_team/tests -q` |

## Switches

| Switch | Used for | What changes |
|---|---|---|
| *(none)* | Task 1 | full S2G-RAG |
| `--no_extractor` | Task 6 | raw documents are appended instead of selected sentences; no selector call |
| `--no_sft` | Task 7 | judge = base Llama-3.2-3B-Instruct, LoRA not loaded |
| `--no_judge` | Task 8 | judge always "insufficient, no gaps": query = question, all T turns |
| `--no_judge --no_extractor` + `--max_turns 1` | Task 9 | Standard RAG: one BM25 retrieval of 6 raw docs, then answer |
| `--no_judge` + `--max_turns 0` | Task 10 | NaiveGen: answer with no context |
| `--stop_only` / `--never_stop` | Ext A1 | judge only stops / judge only writes queries |
| `--no_gap_hints` | Ext A2 | extractor always sees "MISSING FACTS: None." |
| `--max_gap_items K` | sensitivity | K gap items in the query (code default 3, TriviaQA 1) |
| `--reasoner_quant 8bit\|4bit` | Ext B2 | bitsandbytes reasoner |
| `--judge_log F` `--timing_log F` `--meta_out F` | all runs | JSONL logs; outputs unchanged (tested) |
| `--fp16` `--t4x2` | Kaggle | float16 (T4 has no bf16); reasoner split over the two T4s |
| *(always on)* | all runs | a model call that runs out of GPU memory is retried with memory-saving attention, then with a halved batch; calls that fit are unchanged. Counted as `oom_retries` in `run_meta.jsonl` and `timing.jsonl` |
| `--plain` | regression | turns off the two output-preserving speed-ups and the out-of-memory retry |

## Rules

- Batch size 8, first 1000 dev questions, T=4, 6 docs, `--remove_repeat_docs` for every run we compare.
- Never put a token in code or notebooks. On Kaggle use *Add-ons → Secrets → HF_TOKEN*.
- Commit results to `results/runs/<experiment>/` on your branch: `result.json`, `log.txt`, `timing.jsonl`,
  `run_meta.jsonl`, `predictions.csv.gz`, `judge_log.jsonl.gz`.
