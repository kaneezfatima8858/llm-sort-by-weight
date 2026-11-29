#!/usr/bin/env python3
"""Measure how reliably an LLM performs the sort-by-weight task.

One correct answer does not show that an LLM-based program is reliable, so
this script runs four small experiments against one or more Ollama models:

  E1  Repeatability: the exercise prompt repeated at temperature 0 and 0.8.
  E2  Input-order sensitivity: the three objects given in all six orders.
  E3  List length: random sets of 3 to 12 objects with known weights.
  E4  JSON reliability: schema-constrained output versus the prompt alone.

Every call is a single attempt (no retries), so the numbers show the model's
raw behaviour. All models get exactly the same object sets. Results go to:

  results/report.md        summary tables and observations
  results/raw_results.csv  every call with its raw reply, for reproducibility

Usage:
  python3 evaluate.py                          # default model (llama3.2)
  python3 evaluate.py --models llama3.2,qwen2.5:3b
  python3 evaluate.py --quick                  # fewer calls, for a fast check
"""

from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import json
import os
import platform
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import sort_by_weight as sbw

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_FILE = os.path.join(HERE, "benchmark_items.json")

E1, E2, E3, E4 = "E1", "E2", "E3", "E4"

# A client takes (prompt, model, temperature, schema or None) and returns the reply text.
Client = Callable[[str, str, float, Optional[dict]], str]


# ---------------------------------------------------------------- data and metrics

def load_weights(path=BENCHMARK_FILE):
    """Return (exercise weights, benchmark weights), both {name: grams}."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data["exercise_items"], data["benchmark_items"]


def reference_order(objects, weights):
    """The correct order, lightest first, according to the reference weights."""
    return sorted(objects, key=lambda name: weights[name])


def rank_agreement(predicted, reference):
    """Return (Kendall's tau, pairwise accuracy) of `predicted` against `reference`.

    Both lists hold the same items. Pairwise accuracy is the share of item
    pairs that are in the right relative order. Kendall's tau rescales it to
    the range -1 to 1 (1 = same order, 0 = no better than chance, -1 = reversed).
    """
    position = {name: index for index, name in enumerate(predicted)}
    pairs = list(itertools.combinations(reference, 2))
    if not pairs:
        return 1.0, 1.0
    concordant = sum(1 for lighter, heavier in pairs if position[lighter] < position[heavier])
    pairwise = concordant / len(pairs)
    return 2 * pairwise - 1, pairwise


@dataclass
class Trial:
    """One call to the model and how it was scored."""
    model: str
    experiment: str
    condition: str
    number: int
    temperature: float
    schema: bool
    input_order: List[str]
    reference: List[str]
    raw_response: str = ""
    output: List[str] = field(default_factory=list)
    valid: bool = False
    exact: bool = False
    kendall_tau: Optional[float] = None
    pairwise_accuracy: Optional[float] = None
    latency_s: float = 0.0
    error: str = ""


def run_trial(client, model, job):
    """Make one call for `job` and score the reply."""
    experiment, condition, number, objects, reference, temperature, schema = job
    trial = Trial(model, experiment, condition, number, temperature, schema,
                  list(objects), list(reference))
    prompt = sbw.build_prompt(objects)
    start = time.perf_counter()
    trial.raw_response = client(prompt, model, temperature,
                                sbw.build_schema(objects) if schema else None)
    trial.latency_s = time.perf_counter() - start
    try:
        trial.output = sbw.parse_objects(trial.raw_response, objects)
    except sbw.InvalidReply as error:
        trial.error = str(error)
        return trial
    trial.valid = True
    trial.exact = trial.output == list(reference)
    trial.kendall_tau, trial.pairwise_accuracy = rank_agreement(trial.output, reference)
    return trial


# ---------------------------------------------------------------- experiment plan

def plan_jobs(exercise_weights, benchmark_weights, runs=10, trials=5, sizes=(3, 5, 8, 12), seed=42):
    """List every call to make, as (experiment, condition, number, objects,
    reference, temperature, schema). The same plan is used for every model."""
    rng = random.Random(seed)
    exercise = list(sbw.DEFAULT_OBJECTS)
    exercise_ref = reference_order(exercise, exercise_weights)
    jobs = []

    for temperature in (0.0, 0.8):
        for number in range(1, runs + 1):
            jobs.append((E1, f"temperature {temperature:g}", number, exercise,
                         exercise_ref, temperature, True))

    for number, order in enumerate(itertools.permutations(exercise), 1):
        jobs.append((E2, "6 input orders", number, list(order), exercise_ref, 0.0, True))

    names = list(benchmark_weights)
    for size in sizes:
        for number in range(1, trials + 1):
            chosen = rng.sample(names, size)  # a random set, in a random order
            jobs.append((E3, f"{size} objects", number, chosen,
                         reference_order(chosen, benchmark_weights), 0.0, True))

    for schema in (True, False):
        condition = "schema-constrained" if schema else "prompt only"
        for number in range(1, runs + 1):
            jobs.append((E4, condition, number, exercise, exercise_ref, 0.8, schema))

    return jobs


# ---------------------------------------------------------------- summary and report

def summarise(trials):
    """One row per (model, experiment, condition), in the order they were run."""
    groups = {}
    for trial in trials:
        groups.setdefault((trial.model, trial.experiment, trial.condition), []).append(trial)
    rows = []
    for (model, experiment, condition), items in groups.items():
        valid = [t for t in items if t.valid]
        rows.append({
            "model": model,
            "experiment": experiment,
            "condition": condition,
            "n": len(items),
            "valid": len(valid),
            "exact": sum(1 for t in items if t.exact),
            "distinct": len({tuple(t.output) for t in valid}),
            "tau": statistics.mean(t.kendall_tau for t in valid) if valid else None,
            "pairwise": statistics.mean(t.pairwise_accuracy for t in valid) if valid else None,
            "latency": statistics.mean(t.latency_s for t in items),
        })
    return rows


def _pct(part, whole):
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def _num(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _find(rows, model, experiment, condition=None):
    found = [r for r in rows if r["model"] == model and r["experiment"] == experiment
             and (condition is None or r["condition"] == condition)]
    return found


def observations(rows, model):
    """Plain statements of what the numbers show for one model."""
    notes = []
    e1 = {r["condition"]: r for r in _find(rows, model, E1)}
    if "temperature 0" in e1 and "temperature 0.8" in e1:
        cold, warm = e1["temperature 0"], e1["temperature 0.8"]
        notes.append(
            f"Repeatability: at temperature 0, {cold['exact']}/{cold['n']} runs gave the correct "
            f"order, with {cold['distinct']} distinct ordering(s); at temperature 0.8, "
            f"{warm['exact']}/{warm['n']} were correct, with {warm['distinct']} distinct ordering(s).")
    e2 = _find(rows, model, E2)
    if e2:
        r = e2[0]
        verdict = ""
        if r["valid"] == r["n"]:
            verdict = (" The answer did not depend on the input order." if r["distinct"] == 1
                       else " The answer changed with the input order.")
        notes.append(f"Input order: over {r['n']} input orders the model gave {r['distinct']} "
                     f"distinct answer(s), and {r['exact']}/{r['n']} were correct.{verdict}")
    e3 = _find(rows, model, E3)
    if len(e3) >= 2:
        first, last = e3[0], e3[-1]
        notes.append(
            f"List length: exact-order accuracy was {_pct(first['exact'], first['n'])} with "
            f"{first['condition']} and {_pct(last['exact'], last['n'])} with {last['condition']}; "
            f"mean Kendall's tau went from {_num(first['tau'])} to {_num(last['tau'])}.")
    e4 = {r["condition"]: r for r in _find(rows, model, E4)}
    if "schema-constrained" in e4 and "prompt only" in e4:
        s, p = e4["schema-constrained"], e4["prompt only"]
        notes.append(f"JSON: {_pct(s['valid'], s['n'])} of replies were valid with the schema, "
                     f"against {_pct(p['valid'], p['n'])} with the prompt alone.")
    return notes


def _table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines]
    return "\n".join(out)


def build_report(rows, models, settings, info, complete=True):
    """Return the Markdown report as a string."""
    now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    lines = ["# Evaluation report: sorting objects by weight with an LLM", ""]
    if not complete:
        lines += ["> **Partial run:** the evaluation stopped early, so some tables are incomplete.", ""]

    lines += ["## Set-up", ""]
    lines.append(f"- Date: {now}")
    lines.append(f"- Ollama version: {info.get('version', 'unknown')}")
    for model in models:
        details = info.get("models", {}).get(full_model_name(model), {})
        extra = ", ".join(f"{k}: {v}" for k, v in details.items() if v)
        lines.append(f"- Model: `{model}`" + (f" ({extra})" if extra else ""))
    lines.append(f"- Python {platform.python_version()} on {platform.system()} {platform.release()}")
    lines.append(f"- Command: `{settings['command']}`")
    lines.append(f"- Settings: {settings['runs']} runs per condition (E1, E4), {settings['trials']} "
                 f"random sets per list length (E3), list lengths {settings['sizes']}, seed {settings['seed']}")
    lines.append("- Each call is a single attempt with no retries. Every call is logged in `raw_results.csv`.")
    lines.append("")

    lines += ["## Key observations", ""]
    for model in models:
        notes = observations(rows, model)
        if notes:
            if len(models) > 1:
                lines += [f"**{model}**", ""]
            lines += [f"- {note}" for note in notes] + [""]

    lines += ["## E1. Repeatability",
              "",
              "The exercise prompt (pencil, book, paperclip) is sent several times. At temperature 0 "
              "the model should give the same answer every time; a higher temperature adds randomness, "
              "so the spread of answers (run-to-run variance) shows how much a single run can be trusted.",
              ""]
    lines.append(_table(
        ["Model", "Condition", "Valid JSON", "Correct order", "Distinct orderings", "Mean latency (s)"],
        [[r["model"], r["condition"], _pct(r["valid"], r["n"]), _pct(r["exact"], r["n"]),
          r["distinct"], _num(r["latency"])] for r in rows if r["experiment"] == E1]))
    lines.append("")

    lines += ["## E2. Input-order sensitivity",
              "",
              "The same three objects are given in all six possible orders. A reliable model should "
              "give the same, correct answer whatever order the objects are listed in.",
              ""]
    lines.append(_table(
        ["Model", "Input orders", "Valid JSON", "Correct order", "Distinct answers"],
        [[r["model"], r["n"], _pct(r["valid"], r["n"]), _pct(r["exact"], r["n"]), r["distinct"]]
         for r in rows if r["experiment"] == E2]))
    lines.append("")

    lines += ["## E3. List length",
              "",
              "Random sets of objects with known reference weights (see `benchmark_items.json`) are "
              "listed in random order. Exact order is strict (one swap counts as wrong), so Kendall's "
              "tau and pairwise accuracy show how close the answers were.",
              ""]
    lines.append(_table(
        ["Model", "List length", "Valid JSON", "Exact order", "Mean Kendall's tau", "Pairwise accuracy"],
        [[r["model"], r["condition"], _pct(r["valid"], r["n"]), _pct(r["exact"], r["n"]),
          _num(r["tau"]), _num(r["pairwise"])] for r in rows if r["experiment"] == E3]))
    lines.append("")

    lines += ["## E4. JSON reliability",
              "",
              "At temperature 0.8, replies are requested either with Ollama's `format` option (a JSON "
              "schema that constrains the output) or with the prompt alone. A reply is valid only if it "
              "parses as JSON and lists each object exactly once.",
              ""]
    lines.append(_table(
        ["Model", "Output mode", "Valid JSON", "Correct order"],
        [[r["model"], r["condition"], _pct(r["valid"], r["n"]), _pct(r["exact"], r["n"])]
         for r in rows if r["experiment"] == E4]))
    lines.append("")

    lines += ["## Notes and limitations", "",
              "- The samples are small, so the numbers are indicative rather than conclusive.",
              "- Reference weights are typical values, chosen to be far apart so the correct order is clear.",
              "- Temperature 0 makes answers consistent on one machine, but results can still change "
              "with the model version, hardware or Ollama version, which is why these are recorded above.",
              "- The pencil, book and paperclip example is well known and may appear in a model's "
              "training data; E3 uses random sets partly to reduce this effect.",
              ""]
    return "\n".join(lines)


CSV_FIELDS = ["model", "experiment", "condition", "number", "temperature", "schema",
              "input_order", "reference", "output", "valid", "exact", "kendall_tau",
              "pairwise_accuracy", "latency_s", "error", "raw_response"]


def write_csv(path, trials):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for t in trials:
            writer.writerow({
                "model": t.model, "experiment": t.experiment, "condition": t.condition,
                "number": t.number, "temperature": t.temperature, "schema": t.schema,
                "input_order": json.dumps(t.input_order), "reference": json.dumps(t.reference),
                "output": json.dumps(t.output), "valid": t.valid, "exact": t.exact,
                "kendall_tau": "" if t.kendall_tau is None else round(t.kendall_tau, 4),
                "pairwise_accuracy": "" if t.pairwise_accuracy is None else round(t.pairwise_accuracy, 4),
                "latency_s": round(t.latency_s, 3), "error": t.error, "raw_response": t.raw_response,
            })


# ---------------------------------------------------------------- running

def full_model_name(model):
    """Ollama lists 'llama3.2' as 'llama3.2:latest'."""
    return model if ":" in model else model + ":latest"


def ollama_info(host):
    """Return the Ollama version and the downloaded models.

    Raises URLError/OSError if the server cannot be reached.
    """
    base = sbw.normalise_host(host)
    with urllib.request.urlopen(base + "/api/version", timeout=10) as response:
        info = {"version": json.loads(response.read().decode("utf-8")).get("version", "unknown"),
                "models": {}}
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=10) as response:
            for item in json.loads(response.read().decode("utf-8")).get("models", []):
                details = item.get("details") or {}
                info["models"][item.get("name", "")] = {
                    "digest": (item.get("digest") or "")[:12],
                    "parameters": details.get("parameter_size", ""),
                    "quantisation": details.get("quantization_level", ""),
                }
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return info


def ollama_client(host):
    def client(prompt, model, temperature, schema):
        return sbw.ask_llm(prompt, model, host, temperature=temperature, schema=schema)
    return client


def run_all(client, models, jobs, out_dir, settings, info, log=None):
    """Run every job for every model, then write the report and the CSV.

    If the run stops early (an error or Ctrl+C), whatever was collected is
    still written, marked as a partial run, and the error is re-raised.
    """
    log = log or sys.stderr
    trials = []
    total = len(jobs) * len(models)
    complete = False
    try:
        for model in models:
            for job in jobs:
                trial = run_trial(client, model, job)
                trials.append(trial)
                status = "correct" if trial.exact else ("wrong order" if trial.valid else "invalid reply")
                print(f"[{len(trials):>3}/{total}] {model}  {trial.experiment} {trial.condition:<20} "
                      f"#{trial.number:<2} {status:<13} {trial.latency_s:5.1f}s", file=log)
        complete = True
    finally:
        if trials:
            os.makedirs(out_dir, exist_ok=True)
            rows = summarise(trials)
            report = build_report(rows, models, settings, info, complete=complete)
            with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as handle:
                handle.write(report)
            write_csv(os.path.join(out_dir, "raw_results.csv"), trials)
    return trials


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate how reliably LLMs (via Ollama) sort objects by weight.")
    parser.add_argument("--models", default=os.environ.get("OLLAMA_MODEL", sbw.DEFAULT_MODEL),
                        help="comma-separated Ollama models to compare (default: llama3.2)")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", sbw.DEFAULT_HOST),
                        help=f"Ollama server address (default: {sbw.DEFAULT_HOST})")
    parser.add_argument("--runs", type=int, default=10,
                        help="repetitions per condition in E1 and E4 (default: 10)")
    parser.add_argument("--trials", type=int, default=5,
                        help="random object sets per list length in E3 (default: 5)")
    parser.add_argument("--sizes", default="3,5,8,12",
                        help="list lengths for E3, comma-separated (default: 3,5,8,12)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for choosing the object sets (default: 42)")
    parser.add_argument("--quick", action="store_true",
                        help="a fast check with fewer calls (3 runs, 2 sets per length)")
    parser.add_argument("--out", default=os.path.join(HERE, "results"),
                        help="folder for report.md and raw_results.csv (default: results)")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(argv)
    if args.quick:
        args.runs, args.trials = 3, 2

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    exercise_weights, benchmark_weights = load_weights()
    try:
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    except ValueError:
        print("Error: --sizes must be whole numbers separated by commas, e.g. 3,5,8,12", file=sys.stderr)
        return 2
    if not models or args.runs < 1 or args.trials < 1 or not sizes or \
            any(s < 2 or s > len(benchmark_weights) for s in sizes):
        print(f"Error: check the options (list lengths must be between 2 and {len(benchmark_weights)}).",
              file=sys.stderr)
        return 2

    try:
        info = ollama_info(args.host)
    except (urllib.error.URLError, OSError) as error:
        print(f"Error: could not reach Ollama at {sbw.normalise_host(args.host)} ({error}).\n"
              "Hint: make sure Ollama is installed and running (for example: ollama serve).",
              file=sys.stderr)
        return 1
    missing = [m for m in models if info["models"] and full_model_name(m) not in info["models"]]
    if missing:
        print("Error: model(s) not downloaded: " + ", ".join(missing) + "\nHint: "
              + "; ".join(f"ollama pull {m}" for m in missing), file=sys.stderr)
        return 1

    jobs = plan_jobs(exercise_weights, benchmark_weights, args.runs, args.trials, sizes, args.seed)
    settings = {"command": ("python3 evaluate.py " + " ".join(argv)).strip(), "runs": args.runs,
                "trials": args.trials, "sizes": ", ".join(map(str, sizes)), "seed": args.seed}
    print(f"Ollama {info['version']}. Running {len(jobs)} calls per model for: {', '.join(models)}.\n"
          "This can take a few minutes on a laptop.", file=sys.stderr)

    try:
        run_all(ollama_client(args.host), models, jobs, args.out, settings, info)
    except urllib.error.HTTPError as error:
        print(f"Error: Ollama returned HTTP {error.code}: "
              f"{error.read().decode('utf-8', errors='replace')}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as error:
        print(f"Error: lost contact with Ollama ({error}).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Partial results were saved.", file=sys.stderr)
        return 130

    print(f"\nDone. Report: {os.path.join(args.out, 'report.md')}\n"
          f"Raw data: {os.path.join(args.out, 'raw_results.csv')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
