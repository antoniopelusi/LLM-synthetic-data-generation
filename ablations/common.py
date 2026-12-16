"""Shared infrastructure for the prompt-ablation experiments (A, B, C).

Self-contained: does not require the LLM-synthetic-data-generation repo.
The prompt templates, schema tables, validation rules and generation
parameters are embedded verbatim from the paper's configurations
(prompts_data.py), and the datasets are downloaded automatically:

  - Credit  : https://huggingface.co/datasets/pointe77/credit-card-transaction
  - Adult   : https://huggingface.co/datasets/scikit-learn/adult-census-income
  - Bank    : https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset
              (needs Kaggle credentials: KAGGLE_USERNAME / KAGGLE_KEY, or
               ~/.kaggle/kaggle.json — see kagglehub docs)

Requires: torch, transformers, datasets, kagglehub, pandas (generation);
pandas only for evaluation. Generation needs a CUDA GPU.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

from prompts_data import PROMPTS

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUTPUT_DIR = HERE / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"  # one JSON per run; cluster-safe


def save_run_result(result):
    """Atomically write one run's result JSON to outputs/results/<name>.json.
    Per-run files never collide between invocations, so jobs launched
    independently on a cluster each leave their own record; merge them with
    merge_results()."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{result['name']}.json"
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def merge_results(pattern="*.json"):
    """Merge all per-run result JSONs into one list (sorted by name)."""
    import glob
    files = sorted(glob.glob(str(RESULTS_DIR / pattern)))
    return [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]

MODELS = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
}

EXAMPLES_DISCLAIMER = ("The following are real records shown only to "
                       "illustrate the expected format and value ranges.\n")

# ---------------------------------------------------------------------------
# Dataset registry (mirrors the paper's configs)
# ---------------------------------------------------------------------------

DATASETS = {
    "credit": {
        "source": "hf", "hf_id": "pointe77/credit-card-transaction",
        "cache_file": "credit_full.json",
        "drop_columns": ["trans_date_trans_time"],
        "str_fillna_columns": ["zip"],
        "int_to_str_columns": ["merch_zipcode"],
        "cat_cols": ["category", "gender", "state", "job"],
        # high-cardinality categorical features (12+ values, Table tab:vocab)
        "high_card": ["category", "job", "state"],
        # features with >= 20 values: no vocabulary in the base prompts
        "no_vocab": ["job", "state"],
        "label_col": "is_fraud",
    },
    "adult": {
        "source": "hf", "hf_id": "scikit-learn/adult-census-income",
        "cache_file": "adult_full.json",
        "drop_columns": [],
        "cat_cols": ["workclass", "education", "marital.status", "occupation",
                     "relationship", "race", "sex", "native.country", "income"],
        "high_card": ["education", "occupation", "native.country"],
        "no_vocab": ["native.country"],
        "label_col": "income",
    },
    "bank": {
        "source": "kaggle", "kaggle_handle": "janiobachmann/bank-marketing-dataset",
        "kaggle_file": "bank.csv",
        "cache_file": "bank_full.json",
        "drop_columns": [],
        "cat_cols": ["job", "marital", "education", "default", "housing",
                     "loan", "contact", "month", "poutcome", "deposit"],
        "high_card": ["job", "month"],
        "no_vocab": [],
        "label_col": "deposit",
    },
}

TYPE_MAP = {"int": int, "str": str, "float": float}


def required_fields(ds_key):
    """Field -> python type map used for output validation (from the paper)."""
    p = PROMPTS[ds_key]
    fields = {}
    # parse the SCHEMA tables out of the embedded user prompt. The name
    # pattern must allow colons, spaces and digits: "Unnamed: 0" is a real
    # field of the Credit dataset, and a name that is parsed wrongly here
    # makes EVERY generated record fail validation (observed: 904 attempts,
    # 0 valid, infinite retry loop)
    for line in p["user"].splitlines():
        m = re.match(r"^\|\s*`?([^|`]+?)`?\s*\|\s*(int|str|float)\s*\|", line)
        if m and m.group(1).strip() != "Field":
            fields[m.group(1).strip()] = m.group(2)
    return fields


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_table(ds_key, cache_dir=DATA_DIR):
    """Return the full original table as a list of dict records,
    downloading and caching it on first use."""
    ds = DATASETS[ds_key]
    cache = Path(cache_dir) / ds["cache_file"]
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    import pandas as pd
    print(f"{cache} not found, downloading {ds_key}...")
    if ds["source"] == "hf":
        from datasets import load_dataset
        df = load_dataset(ds["hf_id"], split="train").to_pandas()
    else:
        try:
            import kagglehub
        except ImportError:
            sys.exit("kagglehub is required for the Bank dataset "
                     "(pip install kagglehub, and set KAGGLE_USERNAME/"
                     "KAGGLE_KEY or ~/.kaggle/kaggle.json)")
        path = Path(kagglehub.dataset_download(ds["kaggle_handle"]))
        csv = path / ds["kaggle_file"] if path.is_dir() else path
        df = pd.read_csv(csv)
        # dtype normalization: numeric-looking ints stay ints, objects to str
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].fillna("").astype(str)

    for col in ds.get("drop_columns", []):
        if col in df.columns:
            df = df.drop(columns=[col])
    for col in ds.get("str_fillna_columns", []):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in ds.get("int_to_str_columns", []):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: "" if pd.isna(x) else str(int(x)))

    records = df.to_dict(orient="records")
    cache.parent.mkdir(parents=True, exist_ok=True)
    # atomic write: concurrent cluster jobs never read a partial cache
    tmp = cache.with_suffix(cache.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, cache)
    print(f"cached {len(records):,} records -> {cache}")
    return records


def sample_demonstrations(records, n, seed):
    rng = random.Random(seed)
    return rng.sample(records, n)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def value_counts(records, field):
    counts = {}
    for r in records:
        v = r.get(field)
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    total = sum(counts.values())
    return sorted(counts.items(), key=lambda kv: -kv[1]), total


def frequency_cell(records, field, top_k=50):
    ranked, total = value_counts(records, field)
    parts = [f'"{v}": {100 * c / total:.2f}%' for v, c in ranked[:top_k]]
    cell = ", ".join(parts)
    if len(ranked) > top_k:
        rest = sum(c for _, c in ranked[top_k:])
        cell += (f', ... (top {top_k} of {len(ranked)} values shown; '
                 f'remaining {100 * rest / total:.2f}% spread over '
                 f'{len(ranked) - top_k} rarer values)')
    return cell


def vocabulary_cell(records, field):
    ranked, _ = value_counts(records, field)
    if not ranked:
        sys.exit(f"Field '{field}' has no values in the original table.")
    return ", ".join(f'"{v}"' for v, _ in ranked)


def patch_schema_row(prompt, field, *, values=None, distribution=None):
    """Rewrite one Categorical schema-table row
    `| field | type | values | distribution | relations |`."""
    lines = prompt.splitlines()
    out, patched = [], False
    for line in lines:
        m = re.match(rf"^\|\s*{re.escape(field)}\s*\|(.*)$", line)
        if m and not patched:
            cols = [c.strip() for c in ("|" + m.group(1)).split("|")][1:-1]
            if values is not None and len(cols) >= 2:
                cols[1] = values
            if distribution is not None and len(cols) >= 3:
                cols[2] = distribution
            line = "| " + " | ".join([field] + cols) + " |"
            patched = True
        out.append(line)
    if not patched:
        sys.exit(f"Could not find schema row for field '{field}' in the prompt.")
    return "\n".join(out)


def build_prompts(ds_key, records, demos, seed, patch_fn=None):
    """Return (system, user) prompts; mirrors the paper's few-shot pipeline:
    base user prompt (+ optional ablation patches) + # EXAMPLES section."""
    p = PROMPTS[ds_key]
    user_prompt = p["user"] + "\n"
    if patch_fn is not None:
        user_prompt = patch_fn(user_prompt, records)
    if demos > 0:
        demo_records = sample_demonstrations(records, demos, seed)
        # replicate the paper's format: pretty-printed JSON records
        raw = json.dumps(demo_records, indent=2, ensure_ascii=False)
        body = "\n".join(raw.splitlines()[1:-1]).strip()
        user_prompt += "\n# EXAMPLES\n" + EXAMPLES_DISCLAIMER + body + "\n"
    return p["system"], user_prompt, p["assistant"]


# ---------------------------------------------------------------------------
# Standalone generation (mirrors the paper's generation notebook, ICL only)
# ---------------------------------------------------------------------------

def is_valid_record(record, fields, nullable_fields):
    if not isinstance(record, dict):
        return False
    if set(record.keys()) != set(fields.keys()):
        return False
    for field, expected_type in fields.items():
        value = record.get(field)
        if field in nullable_fields:
            if value is not None and not isinstance(value, expected_type):
                return False
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            return False
        if not isinstance(value, expected_type):
            if expected_type is float and isinstance(value, int):
                continue
            return False
    return True


def parse_json_response(response):
    try:
        return json.loads(response.strip().split("```")[0].strip())
    except json.JSONDecodeError:
        return None


def pick_gpu(gpu=None):
    """Bind the process to ONE healthy GPU, before torch initializes CUDA.

    On clusters where the batch system does not set CUDA_VISIBLE_DEVICES
    (or sets it to an unusable value), device_map="auto" shards the model
    over every GPU on the node — including GPUs already occupied by other
    users' processes. The observed failure modes were: no CUDA device at
    all, CUDA OOM against another user's 73 GB process, and generation
    spinning at 100% CPU with zero records. This picks, among the visible
    devices, the one with the most free memory and binds to it. Returns
    (index_or_None, free_mb_or_None)."""
    import subprocess
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return gpu, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,nounits,noheader"], text=True, timeout=30)
        gpus = []
        for line in out.strip().splitlines():
            idx, free = line.split(",")
            gpus.append((int(idx), int(free)))
    except Exception:
        return None, None  # leave the environment untouched
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd.strip():
        try:  # restrict to devices the batch system exposed
            visible = [int(x) for x in cvd.split(",")]
            gpus = [(i, f) for i, f in gpus if i in visible]
        except ValueError:
            pass  # garbage CVD value: ignore it and consider all GPUs
    if not gpus:
        return None, None
    best, free = max(gpus, key=lambda t: t[1])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(best)
    return best, free


def run_generation(ds_key, model_key, demos, seed, patch_fn=None,
                   num_samples=None, output_file=None, cache_dir=DATA_DIR,
                   gpu=None, batch_size=8, top_p=None, temperature=None,
                   min_gpu_free_mb=20 * 1024,
                   max_gpu_wait_s=2 * 60 * 60):
    """Run one ICL generation configuration end-to-end; returns output path.

    `gpu` optionally pins the job to one CUDA device. Otherwise the
    process binds to the visible GPU with the most free memory, and waits
    (up to `max_gpu_wait_s`) for `min_gpu_free_mb` to be free rather than
    spinning forever on a GPU occupied by another user's process."""
    import time
    # reduce allocator fragmentation: a Credit 100-demo run OOMed with
    # 17 GiB reserved-but-unallocated on an 80 GB card, unable to find a
    # contiguous block for the prefill activations
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    idx, _ = pick_gpu(gpu)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds = DATASETS[ds_key]
    p = PROMPTS[ds_key]
    gen = p["gen"]
    num_samples = num_samples or gen["num_samples"]
    fields = {k: TYPE_MAP[v] for k, v in required_fields(ds_key).items()}
    nullable = {"merch_zipcode"} if ds_key == "credit" else set()

    records = load_table(ds_key, cache_dir)
    system_prompt, user_prompt, assistant_prefix = build_prompts(
        ds_key, records, demos, seed, patch_fn)

    if output_file is None:
        output_file = OUTPUT_DIR / f"{ds_key}_{model_key}_icl{demos}_seed{seed}.json"
    output_file = Path(output_file)
    # always create the output directory — jobs crashed on save when it was
    # missing (mkdir used to happen only for auto-named outputs)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # checkpoint file: partial results survive crashes, and the final
    # atomic rename keeps the "output exists, skip" check correct
    partial_file = output_file.with_suffix(output_file.suffix + ".partial")
    if output_file.exists():
        print(f"output exists, skipping generation: {output_file}")
        return output_file

    def set_all_seeds(n):
        random.seed(n)
        import numpy as np
        np.random.seed(n)
        torch.manual_seed(n)
        torch.cuda.manual_seed_all(n)

    set_all_seeds(seed)
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available. Generation requires a GPU.")
    # wait for enough free GPU memory instead of spinning on a busy device.
    # empty_cache first: torch's caching allocator keeps memory of previous
    # configurations in this process reserved at the driver level, which the
    # wait loop would otherwise (mis)read as an occupied GPU
    waited = 0
    torch.cuda.empty_cache()
    while waited < max_gpu_wait_s:
        free_b, total_b = torch.cuda.mem_get_info()  # returns (free, total)
        free_mb = free_b / (1024 * 1024)
        if free_mb >= min_gpu_free_mb:
            print(f"GPU {idx if idx is not None else 0}: "
                  f"{free_mb / 1024:.1f} GB free")
            break
        print(f"GPU {idx if idx is not None else 0} has only "
              f"{free_mb / 1024:.1f} GB free (< {min_gpu_free_mb // 1024} GB); "
              f"waiting 5 min ({waited // 60}/{max_gpu_wait_s // 60} min)...",
              flush=True)
        time.sleep(300)
        waited += 300
    else:
        sys.exit(f"GPU memory did not free up within {max_gpu_wait_s // 60} "
                 f"minutes; exiting instead of spinning. Resubmit the job.")

    model_name = MODELS[model_key]
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # place the whole model on the single bound GPU. device_map="auto"
    # silently offloads layers to CPU when the GPU is full, which turns
    # generation into a multi-hour single-core CPU crawl that looks like
    # a hang; {"": 0} fails loudly instead
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map={"": 0})

    # diagnostics: GPU exclusivity is not enforced on every cluster — other
    # users' processes can land on our GPU mid-run and starve generation
    # into a spin-wait. Log the GPU state so this is visible in job logs.
    import subprocess as _sp
    import threading
    try:
        apps = _sp.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader"], text=True, timeout=20)
        print(f"GPU processes at start (pid, mem):\n{apps}", flush=True)
    except Exception:
        pass
    stop_monitor = threading.Event()

    def gpu_monitor():
        while not stop_monitor.wait(60):
            try:
                out = _sp.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader"], text=True, timeout=20)
                print(f"[gpu-monitor] {out.strip().splitlines()[0]}", flush=True)
            except Exception:
                pass
    threading.Thread(target=gpu_monitor, daemon=True).start()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_prefix},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
        continue_final_message=True)
    prompt_tokens = tokenizer(text, return_tensors="pt").to(model.device)

    model.eval()
    predictions, failed = [], []
    prompt_len = prompt_tokens["input_ids"].shape[1]
    # batched sampling: several records per model call, all from the same
    # prompt with independent sampling — distributionally equivalent to
    # one-record-per-call (as in the paper's notebook), but ~5-8x faster
    batch_size = min(batch_size, num_samples)
    print(f"Batch size: {batch_size}")
    last_ckpt = 0
    from tqdm import tqdm
    with torch.inference_mode(), tqdm(total=num_samples, desc="Generating") as pbar:
        while len(predictions) < num_samples:
            batch_start = time.time()
            bs = min(batch_size, num_samples - len(predictions))
            inputs = {"input_ids": prompt_tokens["input_ids"].repeat(bs, 1)}
            if "attention_mask" in prompt_tokens:
                inputs["attention_mask"] = \
                    prompt_tokens["attention_mask"].repeat(bs, 1)
            outputs = model.generate(
                **inputs,
                max_new_tokens=gen["max_new_tokens"],
                temperature=gen["temperature"] if temperature is None else temperature,
                top_p=gen["top_p"] if top_p is None else top_p,
                do_sample=True,
                repetition_penalty=gen["repetition_penalty"],
                stop_strings=["```"],
                tokenizer=tokenizer,
                pad_token_id=tokenizer.eos_token_id,
            )
            for i in range(bs):
                response = tokenizer.decode(
                    outputs[i, prompt_len:], skip_special_tokens=True)
                parsed = parse_json_response(response.strip())
                if parsed is not None and is_valid_record(
                        parsed, fields, nullable):
                    predictions.append(parsed)
                else:
                    failed.append(response.strip())
            pbar.update(len(predictions) - pbar.n)
            print(f"[batch] +{len(predictions)} valid of {len(predictions) + len(failed)} "
                  f"attempts in {time.time() - batch_start:.0f}s", flush=True)
            # circuit breaker: zero valid records after many attempts means
            # validation is rejecting everything (e.g. a field-name mismatch)
            # — dump the failed responses and exit instead of looping forever
            if not predictions and len(failed) >= 200:
                debug_file = output_file.with_suffix(".debug.json")
                debug_file.write_text(
                    json.dumps(failed[:50], indent=2, ensure_ascii=False),
                    encoding="utf-8")
                sys.exit(f"No valid record in {len(failed)} attempts; the first "
                         f"50 failed responses were saved to {debug_file}. "
                         f"Validation is likely rejecting every output.")
            # checkpoint every 25 records (not every record: the checkpoint
            # rewrites the whole file, so per-record writes are quadratic)
            if len(predictions) - last_ckpt >= 25:
                with open(partial_file, "w", encoding="utf-8") as f:
                    json.dump(predictions, f, indent=2, ensure_ascii=False)
                last_ckpt = len(predictions)

    attempts = len(predictions) + len(failed)
    stop_monitor.set()
    print(f"Done: {len(predictions)} valid in {attempts} attempts "
          f"({len(failed)} discarded, {100 * len(failed) / max(attempts, 1):.2f}%)")
    with open(partial_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    os.replace(partial_file, output_file)  # atomic: complete or nothing
    print(f"Results saved to: {output_file}")
    # release this configuration's model and cache so the next configuration
    # in the same process sees the memory at the driver level (a job once
    # exited here after a 2-hour wait on memory held only by torch's cache)
    del model
    torch.cuda.empty_cache()
    return output_file


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def tvd(original_values, synthetic_values):
    """Total variation distance between empirical distributions."""
    support = set(original_values) | set(synthetic_values)
    n, m = len(original_values), len(synthetic_values)
    if n == 0 or m == 0:
        return 1.0
    return 0.5 * sum(
        abs(original_values.count(x) / n - synthetic_values.count(x) / m)
        for x in support)


def categorical_tvd_table(ds_key, synthetic_records, cache_dir=DATA_DIR):
    """Per-feature and mean categorical TVD of a synthetic sample."""
    records = load_table(ds_key, cache_dir)
    rows = {}
    for field in DATASETS[ds_key]["cat_cols"]:
        orig = [str(r[field]) for r in records]
        syn = [str(r[field]) for r in synthetic_records]
        rows[field] = tvd(orig, syn)
    return rows


def summarize_tvd(ds_key, synthetic_records, cache_dir=DATA_DIR):
    rows = categorical_tvd_table(ds_key, synthetic_records, cache_dir)
    mean_all = sum(rows.values()) / len(rows)
    hc = DATASETS[ds_key]["high_card"]
    mean_hc = sum(rows[f] for f in hc) / len(hc)
    return rows, mean_all, mean_hc
