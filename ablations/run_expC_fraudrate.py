#!/usr/bin/env python3
"""Experiment C — label-frequency stress test.

The Credit prompts already state the fraud base rate (is_fraud 0: 99.42%,
1: 0.58%), yet no ICL configuration in the paper ever generates a
fraudulent record. This experiment quantifies how much the model obeys
explicitly stated frequencies: it varies only the STATED fraud rate
(default: 0.58 control, 5, 20) in the prompt, leaving the data and
everything else unchanged, and reports the generated fraud rate and an
obedience ratio (generated rate / stated rate).

Self-contained: downloads the dataset automatically and runs generation
directly (no repo or notebooks needed). Requires a CUDA GPU to generate.

Example (Credit, Qwen2.5-7B, 10 demonstrations, 3 seeds):
    python3 run_expC_fraudrate.py --model qwen7b --demos 10

Analyze already-generated outputs without regenerating:
    python3 run_expC_fraudrate.py --analyze outputs/credit_qwen7b_icl10_fraudrate5_seed0.json
"""
import argparse
import json
import re
from pathlib import Path

import common

LABEL_FIELD = "is_fraud"


def make_patch(rate_pct):
    cell = f"0: {100 - rate_pct:.2f}%, 1: {rate_pct:.2f}%"

    def patch(user_prompt, records):
        m = re.search(
            rf"^\|\s*{LABEL_FIELD}\s*\|\s*int\s*\|[^|]*\|\s*([^|]*?)\s*\|",
            user_prompt, re.MULTILINE)
        if not m:
            raise SystemExit("Could not find the is_fraud schema row "
                             "in the prompt.")
        start, end = m.span(1)
        return user_prompt[:start] + cell + user_prompt[end:]
    return patch


def analyze(output_file):
    records = json.loads(Path(output_file).read_text(encoding="utf-8"))
    n = len(records)
    fraud = sum(1 for r in records if r.get(LABEL_FIELD) == 1)
    rate = 100 * fraud / n if n else 0.0
    stated = None
    m = re.search(r"fraudrate([\d.]+)", Path(output_file).stem)
    if m:
        stated = float(m.group(1))
    print(f"file:            {output_file}")
    print(f"records:         {n}")
    print(f"fraudulent:      {fraud}  ({rate:.3f}%)")
    if stated is not None:
        print(f"stated in prompt:{stated:.2f}%")
        print(f"obedience ratio: {rate / stated:.3f}"
              f"  (generated rate / stated rate)")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen7b", choices=list(common.MODELS))
    ap.add_argument("--demos", type=int, nargs="+", default=[10])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.58, 5, 20],
                    help="stated fraud percentages (default: 0.58 5 20)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=8,
                    help="records per model call (default: 8; use 4 for "
                         "the long 100-demo Credit prompts to avoid OOM)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="override the nucleus cutoff (default: 0.95 from "
                         "the paper's generation parameters); 1.0 disables "
                         "truncation and tests whether top_p is what blocks "
                         "rare-class generation")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override the sampling temperature (default: 0.8)")
    ap.add_argument("--num-samples", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=None,
                    help="pin the job to this CUDA device (CUDA_VISIBLE_"
                         "DEVICES), so several jobs can share a node")
    ap.add_argument("--dry-run", action="store_true",
                    help="print a patched prompt and exit (dataset is still "
                         "downloaded/cached; no model is loaded)")
    ap.add_argument("--analyze", type=Path,
                    help="instead of generating, analyze an output JSON and "
                         "report the generated vs. stated fraud rate")
    args = ap.parse_args()

    if args.analyze:
        analyze(args.analyze)
        return

    results = []
    for demos in args.demos:
        for seed in args.seeds:
            for rate in args.rates:
                rate_tag = f"{rate:g}"  # 0.58 -> "0.58", 5 -> "5"
                name = (f"credit_{args.model}_icl{demos}_fraudrate{rate_tag}"
                        f"_seed{seed}")
                if args.top_p is not None:
                    name += f"_topp{args.top_p:g}"
                if args.temperature is not None:
                    name += f"_temp{args.temperature:g}"
                print(f"\n=== {name} (stated rate: {rate:g}%) ===")
                records = common.load_table("credit")
                patch = make_patch(rate)
                if args.dry_run:
                    system, user, _ = common.build_prompts(
                        "credit", records, demos, seed, patch)
                    print(f"--- system ---\n{system}\n--- user ---\n{user}")
                    continue
                out = common.run_generation(
                    "credit", args.model, demos, seed, patch,
                    num_samples=args.num_samples,
                    output_file=common.OUTPUT_DIR / f"{name}.json",
                    gpu=args.gpu, batch_size=args.batch_size,
                    top_p=args.top_p, temperature=args.temperature)
                synthetic = json.loads(Path(out).read_text(encoding="utf-8"))
                fraud = sum(1 for r in synthetic if r.get(LABEL_FIELD) == 1)
                gen_rate = 100 * fraud / len(synthetic)
                result = {
                    "experiment": "C", "name": name,
                    "dataset": "credit", "model": args.model,
                    "demos": demos, "seed": seed,
                    "top_p": args.top_p, "temperature": args.temperature,
                    "stated_rate_pct": rate, "fraudulent": fraud,
                    "generated_rate_pct": gen_rate,
                    "obedience_ratio": gen_rate / rate,
                }
                results.append(result)
                common.save_run_result(result)  # cluster-safe per-run record
                print(f"fraudulent: {fraud} of {len(synthetic)} "
                      f"({gen_rate:.3f}%) — stated {rate:g}%, "
                      f"obedience ratio {gen_rate / rate:.3f}")

    if results and not args.dry_run:
        out = common.OUTPUT_DIR / (f"expC_{args.model}_"
                                   f"icl{'-'.join(map(str, args.demos))}"
                                   f"_seed{'-'.join(map(str, args.seeds))}"
                                   f"_results.json")
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nresults saved to {out}")


if __name__ == "__main__":
    main()
