"""Pack 40 stratified normal-EOS MATH-500 traces into a compact integer-only JSONL for gate probing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ep_loop.data import prompt_ids
from ep_loop.evaluation_data import load_evaluation_records
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--responses",
        default="ep_loop_runs/baselines/rad_opd_w0_short8k_step128_math500_tsinghua3090_20261212/results/tau_0.10/responses.jsonl",
    )
    parser.add_argument("--math", default="data/rad_opd_benchmarks/MATH-500/test.jsonl")
    parser.add_argument("--model", default="models/Ouro-1.4B-Thinking")
    parser.add_argument("--per-level", type=int, default=8)
    parser.add_argument("--val-per-level", type=int, default=2)
    parser.add_argument("--out", default="ep_loop_runs/gate_probe_20261224/probe_inputs.jsonl")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(ROOT / args.model, local_files_only=True)
    records, _ = load_evaluation_records(ROOT / args.math, 500, "math500")
    raw_math = [json.loads(line) for line in (ROOT / args.math).read_text().splitlines() if line.strip()]
    meta = {
        r["id"]: dict(input_ids=prompt_ids(tok, r), level=int(raw["level"]))
        for r, raw in zip(records, raw_math, strict=True)
    }

    by_level = defaultdict(list)
    with (ROOT / args.responses).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("finish_reason") != "stop":
                continue
            tokens = row.get("tokens")
            depths = row.get("actual_execution_depths")
            if not tokens or not depths or len(tokens) != len(depths) or len(tokens) < 64:
                continue
            info = meta.get(row["id"])
            if info is None:
                continue
            by_level[info["level"]].append((row["problem_sha256"], row, info))

    out_rows = []
    for level in sorted(by_level):
        items = sorted(by_level[level], key=lambda item: item[0])[: args.per_level]
        for idx, (sha, row, info) in enumerate(items):
            split = "val" if idx >= args.per_level - args.val_per_level else "train"
            out_rows.append(
                dict(
                    id=f"L{level}_{idx:02d}",
                    level=level,
                    split=split,
                    correct=bool(row.get("correct", False)),
                    input_ids=info["input_ids"],
                    tokens=row["tokens"],
                    exit_depths=row["actual_execution_depths"],
                )
            )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as stream:
        for item in out_rows:
            stream.write(json.dumps(item) + "\n")

    n_tr = sum(r["split"] == "train" for r in out_rows)
    n_va = sum(r["split"] == "val" for r in out_rows)
    tot_tok = sum(min(2048, len(r["tokens"]) - 1) for r in out_rows)
    print(f"Wrote {len(out_rows)} traces (train={n_tr}, val={n_va}, capped_decode_tokens={tot_tok}) to {out_path}")


if __name__ == "__main__":
    main()
