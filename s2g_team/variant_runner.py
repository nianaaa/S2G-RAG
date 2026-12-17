"""Run the authors' S2G-RAG loop with on/off switches for our ablations, baselines and extensions.

The authors' file inference/inference_bm25.py is never edited. This script imports it, replaces a
few of its functions *only for the switches you pass*, and then calls its main(). main_batch() looks
its helpers up as module globals at call time, so a replaced function is used by the original loop.

Usage (from the repository root):

    python s2g_team/variant_runner.py [OUR SWITCHES] [THE AUTHORS' ARGUMENTS]

    # Task 1 reference on Kaggle 2 x T4
    python s2g_team/variant_runner.py --fp16 --t4x2 --judge_log runs/x/judge_log.jsonl \
        --timing_log runs/x/timing.jsonl --meta_out runs/x/run_meta.json \
        --experiment_name hotpotqa_s2g_bm25_n1000_t4_k6_full --dataset_name hotpotqa \
        --input_path data/original/hotpotqa_dev.csv --start_index 0 --end_index 1000 \
        --batch_size 8 --max_turns 4 --top_docs 6 --remove_repeat_docs

Switches (see docs/Team_Plan_Detailed.html, section 8 Hossein, step 2):

    Reproduction       --no_extractor (Task 6)   --no_sft (Task 7)   --no_judge (Task 8)
                       Standard RAG = --no_judge --no_extractor + authors' --max_turns 1  (Task 9)
                       NaiveGen     = --no_judge + authors' --max_turns 0                  (Task 10)
    Extension A        --stop_only, --never_stop (A1)   --no_gap_hints (A2)
    Extension B        --reasoner_quant {8bit,4bit} (B2)
    Sensitivity        --max_gap_items K  (paper says K=1, code uses up to 3; TriviaQA 1)
    Logging            --judge_log PATH  --timing_log PATH  --meta_out PATH  (outputs unchanged)
    Platform           --fp16 (no bf16 on T4)  --t4x2 [--max_mem0 6GiB --max_mem1 12GiB]
    Out of memory      always on: a model call that runs out of GPU memory is retried (see _oom_safe)
    Exactness          --plain  (disable Sina's two output-preserving speed-ups and the retry; for regression tests)
"""

import argparse
import contextlib
import functools
import gc
import json
import os
import platform
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Same import path as `python inference/inference_bm25.py` (that file adds the repo root itself).
sys.path.insert(0, os.path.join(REPO_ROOT, "inference"))


# --------------------------------------------------------------------------- arguments
def build_parser():
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("our switches (everything else goes to the authors' parser)")
    g.add_argument("--no_extractor", action="store_true", help="Task 6: append raw docs instead of extracted sentences")
    g.add_argument("--no_sft", action="store_true", help="Task 7: judge = base Llama-3.2-3B without the LoRA")
    g.add_argument("--no_judge", action="store_true", help="Task 8: judge always says (insufficient, no gaps)")
    g.add_argument("--stop_only", action="store_true", help="A1: judge decides stopping, but query is always q")
    g.add_argument("--never_stop", action="store_true", help="A1: gap-guided queries, but never stop before the budget")
    g.add_argument("--no_gap_hints", action="store_true", help="A2: extractor always gets 'MISSING FACTS: None.'")
    g.add_argument("--max_gap_items", type=int, default=None, help="K gap items used to build the query")
    g.add_argument("--reasoner_quant", choices=["8bit", "4bit"], default=None, help="B2: bitsandbytes reasoner")
    g.add_argument("--judge_log", default=None, help="JSONL: one line per judge output (raw text, parse status)")
    g.add_argument("--timing_log", default=None, help="JSONL: one line per batch (seconds, peak GPU memory)")
    g.add_argument("--meta_out", default=None, help="JSON lines: run metadata (switches, dtype, devices, versions)")
    g.add_argument("--fp16", action="store_true", help="force float16 (T4 GPUs have no native bfloat16)")
    g.add_argument("--t4x2", action="store_true", help="place the reasoner mostly on GPU 1 (judge sits on GPU 0)")
    g.add_argument("--max_mem0", default="6GiB", help="--t4x2: reasoner weights allowed on GPU 0")
    g.add_argument("--max_mem1", default="12GiB", help="--t4x2: reasoner weights allowed on GPU 1")
    g.add_argument("--plain", action="store_true", help="no speed-ups, no out-of-memory retry: the authors' code path exactly")
    g.add_argument("--runner_help", action="store_true", help="show this help and exit")
    return p


def parse_flags(argv):
    parser = build_parser()
    flags, rest = parser.parse_known_args(argv)
    if flags.runner_help:
        parser.print_help()
        sys.exit(0)
    if flags.no_judge and (flags.stop_only or flags.never_stop):
        parser.error("--no_judge cannot be combined with --stop_only / --never_stop")
    if flags.stop_only and flags.never_stop:
        parser.error("--stop_only and --never_stop together equal --no_judge; use that instead")
    return flags, rest


def variant_name(flags):
    """Short label for result files, e.g. 'noext', 'nojudge+nohints'."""
    parts = [name for on, name in [
        (flags.no_extractor, "noext"), (flags.no_sft, "nosft"), (flags.no_judge, "nojudge"),
        (flags.stop_only, "stoponly"), (flags.never_stop, "gaponly"), (flags.no_gap_hints, "nohints"),
        (flags.max_gap_items is not None, f"k{flags.max_gap_items}"),
        (flags.reasoner_quant is not None, f"q{flags.reasoner_quant}"),
    ] if on]
    return "+".join(parts) or "full"


# --------------------------------------------------------------------------- helpers
class _JsonlWriter:
    def __init__(self, path):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(self, record):
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class _RecordingTokenizer:
    """Wraps the judge tokenizer and remembers the last batch_decode() result (the judge's raw text).

    Everything else is forwarded unchanged, so the authors' call_suff_gate_batch() runs exactly as written.
    """

    def __init__(self, tok):
        self._tok = tok
        self.last_texts = None

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        out = self._tok.batch_decode(*args, **kwargs)
        self.last_texts = list(out)
        return out

    def __getattr__(self, name):
        return getattr(self._tok, name)


# --------------------------------------------------------------------------- out-of-memory retry
@contextlib.contextmanager
def _memory_saving_attention():
    """Make transformers repeat the key/value heads itself instead of passing enable_gqa=True to torch.

    Without padding (one prompt, or prompts of equal length) transformers sends no mask and sets enable_gqa.
    Only torch's flash kernel supports that, and T4 GPUs do not have it, so torch falls back to its "math"
    kernel, whose memory grows with the square of the prompt length. A single 3,800-token prompt then needs
    about 4 GiB extra. With repeated heads torch can use its memory-efficient kernel on a T4.
    """
    import transformers.integrations.sdpa_attention as sdpa
    original = sdpa.use_gqa_in_sdpa
    sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    try:
        yield
    finally:
        sdpa.use_gqa_in_sdpa = original


def _free_gpu_memory():
    gc.collect()
    cuda = _cuda()
    if cuda:
        cuda.empty_cache()


def _oom_safe(call, n, on_retry):
    """Run call(indices) for prompts 0..n-1 and return its list of outputs, surviving GPU out-of-memory.

    A call that fits runs exactly as before. Only after an out-of-memory error: retry with memory-saving
    attention, then keep halving the batch. One prompt that still does not fit raises the error.
    """
    import torch

    def attempt(indices):
        try:
            return call(indices), None
        except torch.OutOfMemoryError as e:
            return None, str(e)  # keep the text only: the traceback would keep GPU tensors alive

    def retry(indices):
        _free_gpu_memory()
        out, error = attempt(indices)
        if error is None:
            return out
        if len(indices) == 1:
            raise torch.OutOfMemoryError(error)
        half = (len(indices) + 1) // 2
        on_retry("split", len(indices), error)
        return retry(indices[:half]) + retry(indices[half:])

    everything = list(range(n))
    out, error = attempt(everything)
    if error is None:
        return out
    on_retry("memory_saving_attention", n, error)
    with _memory_saving_attention():
        return retry(everything)


# --------------------------------------------------------------------------- patches
def apply_patches(s2g, flags, state=None):
    """Replace functions of the imported inference_bm25 module according to `flags`.

    Returns a dict with run-time state (counters, writers) used for logging and tests.
    """
    state = state if state is not None else {}
    state.setdefault("judge_calls", 0)
    state.setdefault("forced_first_retrievals", 0)
    state.setdefault("batch_index", 0)
    state.setdefault("turn_in_batch", 0)
    state.setdefault("oom_retries", 0)
    state.setdefault("oom_in_batch", [])
    judge_writer = _JsonlWriter(flags.judge_log)
    timing_writer = _JsonlWriter(flags.timing_log)

    # 1) Sina's two speed-ups (Task 1 notebook). Output-preserving: pure caching and GC timing.
    if not flags.plain:
        _load_corpus = s2g.load_corpus_and_searcher
        _split = s2g.split_wiki_sentences
        _split_cached = functools.lru_cache(maxsize=None)(lambda text: tuple(_split(text)))

        def load_corpus_and_searcher(*args, **kwargs):
            gc.disable()
            try:
                return _load_corpus(*args, **kwargs)
            finally:
                gc.enable()
                gc.freeze()

        def split_wiki_sentences(text):
            return list(_split_cached(text))

        s2g.load_corpus_and_searcher = load_corpus_and_searcher
        s2g.split_wiki_sentences = split_wiki_sentences

    # 2) Platform: precision and GPU placement (they change numerics/memory, not the method)
    if flags.fp16:
        import torch
        torch.cuda.is_bf16_supported = lambda *a, **k: False  # the loader then picks torch.float16

    if flags.t4x2 or flags.reasoner_quant:
        import transformers
        _from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

        def from_pretrained(*args, **kwargs):
            # The reasoner is the only model the authors load with device_map="auto"; the judge has none.
            if kwargs.get("device_map") == "auto":
                if flags.t4x2:
                    kwargs["max_memory"] = {0: flags.max_mem0, 1: flags.max_mem1}
                if flags.reasoner_quant:
                    import torch
                    from transformers import BitsAndBytesConfig
                    if flags.reasoner_quant == "4bit":
                        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_compute_dtype=kwargs.get("torch_dtype", torch.float16))
                    else:
                        qcfg = BitsAndBytesConfig(load_in_8bit=True)
                    kwargs["quantization_config"] = qcfg
            model = _from_pretrained(*args, **kwargs)
            dmap = getattr(model, "hf_device_map", None) or {}
            spilled = sorted({str(d) for d in dmap.values() if str(d) in ("cpu", "disk")})
            if flags.t4x2 and spilled:
                # Weights offloaded to cpu/disk are very slow and crashed generation on Kaggle (illegal memory
                # access), so refuse to run rather than produce a broken or 10x slower run.
                raise SystemExit(f"[variant_runner] reasoner did not fit on the GPUs: modules on {spilled} "
                                 f"with max_memory={kwargs.get('max_memory')}. Raise --max_mem0/--max_mem1.")
            return model

        transformers.AutoModelForCausalLM.from_pretrained = from_pretrained

    if flags.reasoner_quant:
        # accelerate refuses to move bitsandbytes models; in single-process inference prepare() only places
        # models on the device, so do that ourselves and leave dispatched/quantized models where they are.
        _Accelerator = s2g.Accelerator

        class QuantSafeAccelerator(_Accelerator):
            def prepare(self, *objs, **kwargs):
                out = []
                for obj in objs:
                    if getattr(obj, "hf_device_map", None) or getattr(obj, "is_loaded_in_4bit", False) \
                            or getattr(obj, "is_loaded_in_8bit", False):
                        out.append(obj)
                    else:
                        out.append(_Accelerator.prepare(self, obj, **kwargs))
                return out[0] if len(out) == 1 else tuple(out)

        s2g.Accelerator = QuantSafeAccelerator

    # 3) Task 7: judge without the LoRA (same prompt, same schema, base weights)
    if flags.no_sft:
        import peft
        peft.PeftModel.from_pretrained = lambda base_model, *a, **k: base_model
        print("[variant_runner] --no_sft: the judge LoRA is NOT loaded (base Llama-3.2-3B-Instruct)", flush=True)

    # 4) Extractor switches
    if flags.no_extractor:  # Task 6: C_t <- C_{t-1} + raw documents; no selector LLM call
        s2g.concat_and_pick_sentences_batch = lambda *a, **kw: [None] * len(kw["titles_batch"] if "titles_batch" in kw else a[1])
        s2g.merge_evidence_only = lambda titles, texts, _ids: s2g.concat_raw_retrieved_docs(titles, texts)
    if flags.no_gap_hints:  # A2: the selector never sees the judge's gap items
        s2g.format_missing_facts_for_selector = lambda *a, **k: "None."

    # 5) Query construction switches
    _build_query = s2g.build_query_from_missing
    if flags.stop_only:  # A1: the judge only decides when to stop; the query is always the question
        s2g.build_query_from_missing = lambda question, missing_facts, max_facts=None, dataset_name=None: question
    elif flags.max_gap_items is not None:
        k = flags.max_gap_items
        s2g.build_query_from_missing = lambda question, missing_facts, max_facts=None, dataset_name=None: \
            _build_query(question, missing_facts, max_facts=k, dataset_name=dataset_name)

    # 5b) Retry a reasoner/extractor/judge call that runs out of GPU memory. Nothing changes for calls that fit.
    if not flags.plain:
        def note_oom(model_name):
            def on_retry(action, n_prompts, error):
                state["oom_retries"] += 1
                state["oom_in_batch"].append({"model": model_name, "action": action, "n_prompts": n_prompts})
                print(f"[variant_runner] out of GPU memory in the {model_name} ({n_prompts} prompts) -> {action}: "
                      f"{error.split(' GPU ')[0]}", flush=True)
            return on_retry

        _reasoner = s2g.call_reasoner_batch
        _judge = s2g.call_suff_gate_batch

        def call_reasoner_batch(system_prefixes, task_contents, *args, **kwargs):
            def call(idx):
                prefixes = system_prefixes if isinstance(system_prefixes, str) else [system_prefixes[i] for i in idx]
                return _reasoner(prefixes, [task_contents[i] for i in idx], *args, **kwargs)
            return _oom_safe(call, len(task_contents), note_oom("reasoner"))

        def call_suff_gate_batch(questions, evidence_contexts, gate_model_obj, gate_tokenizer_obj, *args, **kwargs):
            raw_texts = {}

            def call(idx):
                rec = _RecordingTokenizer(gate_tokenizer_obj)
                verdicts, gaps = _judge([questions[i] for i in idx], [evidence_contexts[i] for i in idx],
                                        gate_model_obj, rec, *args, **kwargs)
                raw_texts.update(zip(idx, rec.last_texts or []))
                return list(zip(verdicts, gaps))

            pairs = _oom_safe(call, len(questions), note_oom("judge"))
            if isinstance(gate_tokenizer_obj, _RecordingTokenizer):  # the judge log needs the whole batch's texts
                gate_tokenizer_obj.last_texts = [raw_texts.get(i) for i in range(len(questions))]
            return [v for v, _ in pairs], [g for _, g in pairs]

        s2g.call_reasoner_batch = call_reasoner_batch
        s2g.call_suff_gate_batch = call_suff_gate_batch

    # 6) Judge switches (+ logging). Order: log the real judge first, then override its decision.
    _gate = s2g.call_suff_gate_batch

    def logged_gate(questions, evidence_contexts, gate_model_obj, gate_tokenizer_obj, *args, **kwargs):
        rec = _RecordingTokenizer(gate_tokenizer_obj)
        verdicts, gaps = _gate(questions, evidence_contexts, gate_model_obj, rec, *args, **kwargs)
        texts = rec.last_texts or [None] * len(questions)
        for i, (q, ctx) in enumerate(zip(questions, evidence_contexts)):
            raw = texts[i] if i < len(texts) else None
            parsed = s2g.safe_json_load((raw or "").strip()) if raw is not None else None
            suff = parsed.get("sufficient", None) if isinstance(parsed, dict) else None
            judge_writer.write({
                "batch": state["batch_index"], "turn": state["turn_in_batch"], "question": q,
                "context_words": len((ctx or "").split()), "raw": raw,
                "parsed_ok": isinstance(parsed, dict),
                "sufficient_type": type(suff).__name__ if isinstance(parsed, dict) else None,
                "sufficient_raw": suff if isinstance(suff, (bool, int, float, str)) or suff is None else str(suff),
                "string_bool": isinstance(suff, str),
                "n_gap_items": len(gaps[i]) if isinstance(gaps[i], list) else None,
                "verdict": bool(verdicts[i]),
            })
        return verdicts, gaps

    gate = logged_gate if flags.judge_log else _gate

    if flags.no_judge:  # Task 8: never sufficient, never any gap -> query = q, all T turns, de-dup gives new docs
        def gate_fn(questions, *args, **kwargs):
            return [False] * len(questions), [[] for _ in questions]
    elif flags.never_stop:  # A1: keep the judge's gaps (queries), drop its stop decision
        def gate_fn(*args, **kwargs):
            verdicts, gaps = gate(*args, **kwargs)
            return [False] * len(verdicts), gaps
    else:
        gate_fn = gate

    def counted_gate(*args, **kwargs):
        state["judge_calls"] += 1
        try:
            return gate_fn(*args, **kwargs)
        finally:
            state["turn_in_batch"] += 1

    s2g.call_suff_gate_batch = counted_gate

    # 7) Count the undocumented "force one retrieval at turn 0" rule (inference_bm25.py:351-353)
    _force = s2g.should_force_first_retrieval

    def should_force_first_retrieval(turn, evidence_context, verdict):
        forced = _force(turn, evidence_context, verdict)
        if forced:
            state["forced_first_retrievals"] += 1
            judge_writer.write({"batch": state["batch_index"], "turn": turn, "event": "forced_first_retrieval"})
        return forced

    s2g.should_force_first_retrieval = should_force_first_retrieval

    # 8) Per-batch timing and peak GPU memory
    _main_batch = s2g.main_batch

    def main_batch(*args, **kwargs):
        state["turn_in_batch"] = 0
        state["oom_in_batch"] = []
        n = len(kwargs.get("task_contents", args[0] if args else []))
        cuda = _cuda()
        if cuda:
            for d in range(cuda.device_count()):
                cuda.reset_peak_memory_stats(d)
            cuda.synchronize()
        t0 = time.perf_counter()
        try:
            return _main_batch(*args, **kwargs)
        finally:
            if cuda:
                cuda.synchronize()
            seconds = time.perf_counter() - t0
            peak = [round(cuda.max_memory_allocated(d) / 2**30, 2) for d in range(cuda.device_count())] if cuda else []
            timing_writer.write({
                "batch": state["batch_index"], "n_questions": n, "seconds": round(seconds, 3),
                "sec_per_question": round(seconds / max(1, n), 3), "judge_calls": state["turn_in_batch"],
                "peak_gib": peak, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                **({"oom_retries": state["oom_in_batch"]} if state["oom_in_batch"] else {}),
            })
            state["batch_index"] += 1
            state["questions_done"] = state.get("questions_done", 0) + n
            print(f"[variant_runner] batch {state['batch_index']}: {n} q in {seconds:.1f}s "
                  f"({state['questions_done']} q this session), judge calls {state['turn_in_batch']}, "
                  f"peak GiB {peak}", flush=True)

    s2g.main_batch = main_batch

    # 9) Record what was actually loaded (dtype, device placement)
    _load = s2g.load_reasoner_and_gate

    def load_reasoner_and_gate(args):
        loaded = _load(args)
        _, reasoner, _, judge = loaded
        state["models"] = {"reasoner": _describe_model(reasoner), "judge": _describe_model(judge)}
        print("[variant_runner] loaded:", json.dumps(state["models"]), flush=True)
        return loaded

    s2g.load_reasoner_and_gate = load_reasoner_and_gate
    return state


def _cuda():
    try:
        import torch
        return torch.cuda if torch.cuda.is_available() else None
    except Exception:
        return None


def _describe_model(m):
    if m is None:
        return None
    info = {"class": type(m).__name__, "dtype": str(getattr(m, "dtype", None))}
    dmap = getattr(m, "hf_device_map", None)
    if dmap:
        counts = {}
        for dev in dmap.values():
            counts[str(dev)] = counts.get(str(dev), 0) + 1
        info["modules_per_device"] = counts
    else:
        try:
            info["device"] = str(next(m.parameters()).device)
        except Exception:
            pass
    for attr in ("is_loaded_in_4bit", "is_loaded_in_8bit"):
        if getattr(m, attr, False):
            info[attr] = True
    info["has_lora"] = type(m).__name__.startswith("Peft")
    return info


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "peft", "accelerate", "pyserini", "bitsandbytes"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    cuda = _cuda()
    if cuda:
        out["gpus"] = [cuda.get_device_name(d) for d in range(cuda.device_count())]
    return out


def _git_commit():
    try:
        import subprocess
        return subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------- main
def main(argv=None):
    flags, rest = parse_flags(sys.argv[1:] if argv is None else argv)
    sys.argv = [os.path.join(REPO_ROOT, "inference", "inference_bm25.py")] + rest  # the authors' parse_args()

    import inference_bm25 as s2g

    state = apply_patches(s2g, flags)
    print(f"[variant_runner] variant={variant_name(flags)}  switches={ {k: v for k, v in vars(flags).items() if v} }",
          flush=True)
    t0 = time.time()
    status = "error"
    try:
        s2g.main()
        status = "ok"
    finally:
        if flags.meta_out:
            os.makedirs(os.path.dirname(os.path.abspath(flags.meta_out)), exist_ok=True)
            meta = {
                "variant": variant_name(flags), "switches": vars(flags), "authors_args": rest,
                "status": status, "wall_seconds": round(time.time() - t0, 1),
                "judge_calls": state.get("judge_calls"),
                "forced_first_retrievals": state.get("forced_first_retrievals"),
                "oom_retries": state.get("oom_retries"),
                "batches": state.get("batch_index"), "models": state.get("models"),
                "fork_commit": _git_commit(), "versions": _versions(),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(flags.meta_out, "a", encoding="utf-8") as f:  # one line per session (runs can resume)
                f.write(json.dumps(meta, default=str) + "\n")


if __name__ == "__main__":
    main()
