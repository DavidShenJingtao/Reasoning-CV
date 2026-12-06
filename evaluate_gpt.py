"""Reasoning-CV evaluation via OpenAI or NUS SoCLaaS."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = ("FEVEROUS", "HOVER", "Healthver_test")
DATASETS = (*CORE, "LLM-AggreFact_test", "Scifact_train", "Scifact_dev", "VitaminC_dev", "VitaminC_test",
            "Open_FEVEROUS", "Open_HOVER", "Open_Healthver_test")
SOC_MODEL = "gpt-oss-120b"
SOC_URL = "https://soclaas-api.comp.nus.edu.sg/v1"
MODELS = ("gpt-6.2-astra", "gpt-6.2-sol", SOC_MODEL)
PREFIX = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
SUFFIX = "\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

BINARY = """Task: Validate the following claim using the provided context.
Your goal is to determine whether the claim can be supported by the context. Choose between "support" or "refute".

Instructions:
1. Analyze the claim step by step, verifying each crucial component in the claim as they appear.
2. Structure your reasoning on crucial components in the claim in detailed steps, from 1 to a maximum of 10. Make sure each step is the smallest possible logical unit necessary for validation.
3. Ensure that your reasoning correlates consistently with your conclusion. Use "##" to format each step clearly, e.g., "## Reasoning Step 1".
4. Finally, conclude with either "support" or "refute" enclosed in a pair of curly braces, noting the overall judgment regarding the claim.

Context: {context}

Claim: {claim}"""

TERNARY = """Task: Validate the following claim using the provided context. 
Your goal is to determine whether the claim can be supported with the context. Choose between "support", "refute", or "not enough information".

Instructions:
1. Analyze the claim step by step, verifying each crucial component in the claim as they appear.
2. Structure your reasoning on crucial components in the claim in detailed steps, from 1 to a maximum of 10. Make sure each step is the smallest possible logical unit necessary for validation.
3. Ensure that your reasoning correlates consistently with your conclusion. Use "##" to format each step clearly, e.g., "## Reasoning Step 1".
4. Finally, conclude with "support", "refute", or "not enough information" enclosed in a pair of curly braces, noting the overall judgment regarding the claim.

Context: {context}

Claim: {claim}"""


MAX_MODEL_LEN = 4000
COMPLETION_RESERVE = 600


def _token_count(tokenizer, text):
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


def truncate_context_if_needed(tokenizer, full_prompt, context, max_model_len, completion_reserve):
    prompt_limit = max_model_len - completion_reserve
    original_token_count = _token_count(tokenizer, full_prompt)
    if original_token_count <= prompt_limit:
        return context
    if not context:
        return context

    truncation_ratio = prompt_limit / original_token_count
    truncated_char_count = max(1, int(len(context) * truncation_ratio * 0.95))
    truncated_context = context[:truncated_char_count]
    truncated_prompt = full_prompt.replace(context, truncated_context, 1)

    while _token_count(tokenizer, truncated_prompt) > prompt_limit and truncated_char_count > 1:
        truncated_char_count = max(1, int(truncated_char_count * 0.95))
        truncated_context = context[:truncated_char_count]
        truncated_prompt = full_prompt.replace(context, truncated_context, 1)

    return truncated_context

def make_prompt(row, ternary, tokenizer):
    template = TERNARY if ternary else BINARY
    evidence = row["evidence"]
    wrapped = PREFIX + template.format(context=evidence, claim=row["claim"]) + SUFFIX
    short = truncate_context_if_needed(tokenizer, wrapped, evidence, MAX_MODEL_LEN, COMPLETION_RESERVE)
    # Match the local evaluator's first-occurrence replacement before unwrapping.
    return wrapped.replace(evidence, short, 1)[len(PREFIX):-len(SUFFIX)], short != evidence


def judge(dataset, label, text, ternary):
    matches = re.findall(r'\{([^{}]*)\}', text)
    line = str(matches)
    allowed = ["support", "refute"] + (["not enough information"] if ternary else [])
    invalid = len(matches) != 1 or matches[0].lower() not in allowed
    positive, neutral = {
        "Healthver_test": ("Supports", "Neutral"),
        "Scifact": ("SUPPORT", "UNKNOWN"),
        "VitaminC": ("SUPPORTS", "NOT ENOUGH INFO"),
        "LLM-AggreFact": (1, None),
    }.get(dataset if dataset == "Healthver_test" else dataset.split("_")[0], ("supports", None))
    if ternary:
        gold = 2 if label == positive else int(label == neutral)
        if line in ("['support']", "['Support']"):
            prediction = 2
        elif line in ("['refute']", "['Refute']"):
            prediction = 0
        else:
            prediction = 1
    else:
        gold = int(label == positive)
        prediction = int("support" in line or "Support" in line)
    return gold, prediction, invalid


def request_verdict(client, args, prompt, key):
    if args.model == SOC_MODEL:
        from openai import APIStatusError

        # Allow the shared gateway to recover after the SDK's short retries.
        delays = iter((60, 120, 240, 480, 900))
        while True:
            try:
                response = client.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": prompt}],
                    max_tokens=args.max_output_tokens, temperature=0,
                )
                break
            except APIStatusError as exc:
                if exc.status_code != 503:
                    raise
                delay = next(delays, None)
                if delay is None:
                    raise RuntimeError(f"{key}: SoCLaaS still returns 503. Rerun with the same output directory to resume.") from exc
                print(f"{key}: SoCLaaS returned 503; retrying in {delay}s", flush=True)
                time.sleep(delay)
        choice = response.choices[0]
        if choice.finish_reason not in ("stop", "length", "content_filter"):
            raise RuntimeError(f"Unexpected chat finish reason: {choice.finish_reason}")
        status = "completed" if choice.finish_reason == "stop" else "incomplete"
        return response, status, choice.message.content or ""
    response = client.responses.create(model=args.model, input=prompt,
        reasoning={"effort": args.effort}, max_output_tokens=args.max_output_tokens,
        store=False)
    if response.status not in ("completed", "incomplete"):
        raise RuntimeError(f"Unexpected response status: {response.status}")
    return response, response.status, response.output_text or ""


def iter_predictions(args, client, tokenizer, db, dataset, mode, rows):
    # Only HTTP requests run on workers. The main thread owns the SQLite connection.
    pending = {}

    def collect_ready():
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            key, digest, row, truncated = pending.pop(future)
            response, status, text = future.result()
            with db:
                db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)",
                           (key, digest, text, status, response.model, response.id,
                            response.usage.model_dump_json() if response.usage else None, truncated))
            yield row, text, status

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(rows):
            prompt, truncated = make_prompt(row, mode == "ternary", tokenizer)
            key = f"{dataset}/{mode}/{i}"
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            saved = db.execute("SELECT digest, text, status FROM predictions WHERE id=?", (key,)).fetchone()
            if saved:
                old_digest, text, status = saved
                if old_digest != digest:
                    raise ValueError(f"Prompt changed at {key}. Use a fresh output directory.")
                yield row, text, status
                continue
            future = pool.submit(request_verdict, client, args, prompt, key)
            pending[future] = (key, digest, row, truncated)
            if len(pending) == args.workers:
                yield from collect_ready()
        while pending:
            yield from collect_ready()


def evaluate(args, client, tokenizer, db):
    from sklearn.metrics import accuracy_score, f1_score

    summaries = []
    for dataset in args.datasets:
        rows = json.loads((ROOT / "testset" / (dataset + ".json")).read_text(encoding="utf-8"))
        base_dataset = dataset.removeprefix("Open_")
        if dataset == "Open_HOVER":
            # Open_HOVER stores retrieved evidence but omits the hop metadata.
            original = json.loads((ROOT / "testset" / "HOVER.json").read_text(encoding="utf-8"))
            for row, reference in zip(rows, original, strict=True):
                if (row["claim"], row["label"]) != (reference["claim"], reference["label"]):
                    raise ValueError("Open_HOVER rows do not align with HOVER for hop scoring")
                row["num_hops"] = reference["num_hops"]
        modes = [False] if base_dataset in ("FEVEROUS", "HOVER", "LLM-AggreFact_test") else [False, True]
        for ternary in modes:
            groups = {}
            mode = "ternary" if ternary else "binary"
            selected = rows[:args.limit]
            predictions = iter_predictions(args, client, tokenizer, db, dataset, mode, selected)
            for count, (row, text, status) in enumerate(predictions, 1):
                gold, pred, invalid = judge(base_dataset, row["label"], text, ternary)
                group = f"{dataset}-{row['num_hops']}hop" if base_dataset == "HOVER" else dataset
                groups.setdefault(group, []).append((gold, pred, invalid, status == "incomplete"))
                if count % 25 == 0:
                    print(f"{dataset} {mode}: {count}/{len(selected)}", flush=True)
            for group, records in sorted(groups.items()):
                gold, pred, invalid, incomplete = zip(*records)
                result = dict(dataset=group, mode=mode, n=len(records),
                              accuracy=float(accuracy_score(gold, pred)),
                              macro_f1=float(f1_score(gold, pred, average="macro")),
                              invalid=sum(invalid), incomplete=sum(incomplete))
                print(json.dumps(result), flush=True)
                summaries.append(result)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--tokenizer", required=True, help="Local Llama tokenizer used in the checkpoint evaluation")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=CORE)
    parser.add_argument("--limit", type=int, help="Use the first N rows per file, for pipeline checks")
    parser.add_argument("--output", type=Path, default=ROOT / "results_gpt")
    parser.add_argument("--effort", choices=("low", "medium", "high"), help="Astra/Sol only, default medium")
    parser.add_argument("--max-output-tokens", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=1, help="Maximum simultaneous API requests (default 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.tokenizer.strip():
        parser.error("--tokenizer is empty. Set TOKENIZER in this shell or pass the Llama SFT directory directly.")
    args.tokenizer = Path(args.tokenizer).expanduser()
    if not args.tokenizer.is_dir():
        parser.error(f"Local tokenizer directory does not exist: {args.tokenizer}")
    if (args.limit is not None and args.limit < 1) or args.max_output_tokens < 1:
        parser.error("limits must be positive")

    from openai import OpenAI
    from transformers import AutoTokenizer

    if args.model == SOC_MODEL:
        if args.effort:
            parser.error("--effort is only supported for Astra and Sol")
        key = os.environ.get("SOCLAAS_API_KEY")
        if not key:
            parser.error("Export SOCLAAS_API_KEY for gpt-oss-120b")
        client = OpenAI(api_key=key, base_url=SOC_URL, timeout=180, max_retries=4)
    else:
        args.effort = args.effort or "medium"
        client = OpenAI(timeout=180, max_retries=4)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load the local tokenizer from {args.tokenizer.resolve()}. "
                     f"Use the tokenizer directory from the Llama SFT evaluation. ({type(exc).__name__})")
    folder = args.output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "predictions.sqlite")) as db:
        settings = json.dumps(dict(endpoint=str(client.base_url), model=args.model, effort=args.effort,
                                   max_output_tokens=args.max_output_tokens), sort_keys=True)
        db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, settings TEXT)")
        db.execute("INSERT OR IGNORE INTO config VALUES (1,?)", (settings,))
        if db.execute("SELECT settings FROM config WHERE id=1").fetchone()[0] != settings:
            raise ValueError("API configuration changed. Choose a different --output directory.")
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, digest TEXT,
                    text TEXT, status TEXT, model TEXT, response_id TEXT, usage TEXT, truncated INTEGER)""")
        db.commit()
        results = evaluate(args, client, tokenizer, db)
    report = dict(model=args.model, datasets=args.datasets, limit=args.limit, results=results)
    temporary = folder / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, folder / "summary.json")


if __name__ == "__main__":
    main()
