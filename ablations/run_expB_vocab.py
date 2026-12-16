#!/usr/bin/env python3
"""Experiment B — full vocabulary in the prompt.

Adds the full value list (vocabulary, no frequencies) of the 3 categorical
features with 20 or more distinct values (`job` and `state` on Credit,
`native.country` on Adult) to the "Values" column of the prompt's
Categorical schema table. These are exactly the features whose values the
base prompts do NOT list, so this isolates the effect of value coverage
from that of frequency knowledge. Bank has no such feature and is
therefore not applicable.

Self-contained: downloads the datasets automatically and runs generation
directly (no repo or notebooks needed). Requires a CUDA GPU to generate.

Example (Credit and Adult, Qwen2.5-7B, 100 demonstrations, 3 seeds):
    python3 run_expB_vocab.py --dataset credit adult --model qwen7b --demos 100
"""
import argparse
import json
from pathlib import Path

import common


def make_patch(ds_key):
    def patch(user_prompt, records):
        for field in common.DATASETS[ds_key]["no_vocab"]:
            user_prompt = common.patch_schema_row(
                user_prompt, field,
                values=common.vocabulary_cell(records, field))
        return user_prompt
    return patch


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, nargs="+",
                    choices=[d for d, v in common.DATASETS.items()
                             if v["no_vocab"]],
                    help="datasets with >= 20-value features: credit, adult")
    ap.add_argument("--model", default="qwen7b", choices=list(common.MODELS))
    ap.add_argument("--demos", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=8,
                    help="records per model call (default: 8; use 4 for "
                         "the long 100-demo Credit prompts to avoid OOM)")
    ap.add_argument("--num-samples", type=int, default=None)
    ap.add_argument("--include-base", action="store_true",
                    help="also run the unpatched base prompt for comparison")
    ap.add_argument("--gpu", type=int, default=None,
                    help="pin the job to this CUDA device (CUDA_VISIBLE_"
                         "DEVICES), so several jobs can share a node")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the patched prompt and exit (datasets are "
                         "still downloaded/cached; no model is loaded)")
    args = ap.parse_args()

    results = []
    for dataset in args.dataset:
        patch = make_patch(dataset)
        for demos in args.demos:
            for seed in args.seeds:
                # tags carry the experiment letter so A's and B's base runs
                # never write the same file
                variants = [("Bvocab", patch)]
                if args.include_base:
                    variants.append(("Bbase", None))
                for tag, patch_fn in variants:
                    name = (f"{dataset}_{args.model}_icl{demos}_{tag}"
                            f"_seed{seed}")
                    print(f"\n=== {name} ===")
                    records = common.load_table(dataset)
                    if args.dry_run:
                        system, user, _ = common.build_prompts(
                            dataset, records, demos, seed, patch_fn)
                        print(f"--- system ---\n{system}\n--- user ---\n{user}")
                        continue
                    out = common.run_generation(
                        dataset, args.model, demos, seed, patch_fn,
                        num_samples=args.num_samples,
                        output_file=common.OUTPUT_DIR / f"{name}.json",
                        gpu=args.gpu, batch_size=args.batch_size)
                    synthetic = json.loads(Path(out).read_text(encoding="utf-8"))
                    rows, mean_all, mean_hc = common.summarize_tvd(
                        dataset, synthetic)
                    result = {
                        "experiment": "B", "name": name,
                        "dataset": dataset, "model": args.model,
                        "demos": demos, "seed": seed, "variant": tag,
                        "categorical_tvd": rows,
                        "mean_categorical_tvd": mean_all,
                        "mean_high_card_tvd": mean_hc,
                    }
                    results.append(result)
                    common.save_run_result(result)  # cluster-safe per-run record
                    print(f"mean categorical TVD: {mean_all:.3f} "
                          f"(high-cardinality features: {mean_hc:.3f})")

    if results and not args.dry_run:
        out = common.OUTPUT_DIR / (f"expB_{args.model}_"
                                   f"icl{'-'.join(map(str, args.demos))}"
                                   f"_seed{'-'.join(map(str, args.seeds))}"
                                   f"_results.json")
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nresults saved to {out}")


if __name__ == "__main__":
    main()
