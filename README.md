<div align="center">

# Sort by Weight with an LLM

**Ask a local LLM to sort objects by weight, get structured JSON back, and measure how reliable the answers really are.**

[![tests](https://github.com/kaneezfatima8858/llm-sort-by-weight/actions/workflows/tests.yml/badge.svg)](https://github.com/kaneezfatima8858/llm-sort-by-weight/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama-000000?logo=ollama&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none-2ea44f)
![Output](https://img.shields.io/badge/output-JSON%20schema-6f42c1)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Evaluation](#evaluating-reliability) · [Research link](#why-this-matters-for-my-research) · [Tests](#tests)

</div>

---

## Overview

`sort_by_weight.py` sends a prompt to a model running locally with [Ollama](https://ollama.com), receives a JSON reply, validates it and prints the objects from lightest to heaviest.

One correct answer does not show that an LLM-based program is reliable, so `evaluate.py` adds a small **reliability evaluation**. These are the same questions my proposed research on LLM agents for issue-tracking data will need to answer.

| Feature | What it means |
|---|---|
| **Structured output** | A JSON schema passed to Ollama allows only the given object names, in the right number |
| **Validation and retries** | Every reply is parsed and checked; an invalid reply is asked again |
| **Reliability evaluation** | Four experiments, 66 model calls, a Markdown report and a CSV of every raw reply |
| **No dependencies** | Python standard library only, so there is nothing to `pip install` |
| **Tested** | 31 tests, run automatically on GitHub on Python 3.11 to 3.14 |

## Quick start

```bash
ollama pull llama3.2
python3 sort_by_weight.py
```

```text
paperclip
pencil
book
```

> [!TIP]
> On Windows, use `py` instead of `python3`.

## How it works

```mermaid
flowchart LR
    A["Objects<br/>pencil, book, paperclip"] --> B["Prompt + JSON schema"]
    B --> C["Ollama<br/>local LLM"]
    C --> D["JSON reply"]
    D --> E{"Valid?"}
    E -- "yes" --> F["Print lightest<br/>to heaviest"]
    E -- "no: ask again" --> C
```

1. **Prompt.** The exercise prompt asks for a JSON document only. The format example uses placeholders (`"<lightest>", "...", "<heaviest>"`) rather than real names, so the prompt does not give away the answer.
2. **Structured output.** Ollama's `format` option receives a JSON schema: an `"objects"` array whose items must be one of the given names, with exactly as many items as objects.
3. **Consistency.** `temperature` is `0`, so the same prompt gives the same answer as far as possible.
4. **Validation.** The reply must be valid JSON listing each object exactly once. Invalid replies are retried, up to three times in total.
5. **Clean output.** Results go to standard output, one per line; messages and errors go to standard error, with a clear hint if Ollama is not running or the model is missing.

<details>
<summary><b>All command-line options</b></summary>

<br>

| Option | Default | Description |
|---|---|---|
| `--model` | `llama3.2` | Ollama model to use (or set `OLLAMA_MODEL`) |
| `--host` | `http://localhost:11434` | Address of the Ollama server (or set `OLLAMA_HOST`) |
| `--objects` | `pencil, book, paperclip` | Comma-separated objects to sort |
| `--retries` | `3` | How many times to ask in total if a reply is invalid |
| `--temperature` | `0` | Sampling temperature; `0` gives the most consistent answers |
| `--no-schema` | off | Ask for JSON in the prompt only, without schema-constrained output |
| `--show-raw` | off | Also print the raw JSON reply (to standard error) |

```bash
python3 sort_by_weight.py --model mistral
python3 sort_by_weight.py --objects "car, apple, AA battery, blue whale" --show-raw
```

</details>

## Evaluating reliability

`evaluate.py` runs four experiments. Each call is a single attempt with no retries, so the numbers show the model's raw behaviour, and every model receives exactly the same object sets.

| | Experiment | Question | Design |
|---|---|---|---|
| **E1** | Repeatability | Does the same prompt always give the same answer? | Exercise prompt, 10 runs at temperature 0 and 10 at 0.8 |
| **E2** | Input order | Does the order the objects are listed in change the answer? | Pencil, book and paperclip in all 6 orders |
| **E3** | List length | How does accuracy change as the task gets harder? | 5 random sets each of 3, 5, 8 and 12 objects with known weights |
| **E4** | JSON reliability | How much does schema-constrained output help? | 10 runs with the schema and 10 with the prompt alone |

**Metrics:** valid-JSON rate, exact-order accuracy, number of distinct orderings (run-to-run variation), latency, and for longer lists **Kendall's tau** and **pairwise accuracy**, which show how close an answer is even when it is not exactly right.

```bash
python3 evaluate.py                               # default model, 66 calls
python3 evaluate.py --models llama3.2,qwen2.5:3b  # compare two models
python3 evaluate.py --quick                       # 26 calls, for a fast check
```

> [!NOTE]
> **My results** are in [`results/report.md`](results/report.md): set-up details, key observations and summary tables. Every raw reply is in [`results/raw_results.csv`](results/raw_results.csv), and the report records the date, Ollama version and model digest so the run can be repeated.

### Results at a glance

From my run with `llama3.2` (3.2B, Q4_K_M) on Ollama 0.40.19. Full details are in [`results/report.md`](results/report.md).

| | Result | What it suggests |
|---|---|---|
| **E1** Repeatability | 10/10 correct at temperature 0 and at 0.8, with the same ordering every time | Fully consistent on the exercise prompt |
| **E2** Input order | Correct for only 2 of the 6 input orders, with 3 different answers | The answer depends on how the prompt is written; the model may partly remember the well-known example |
| **E3** List length | Exact order in 0 to 40% of random sets, but mean Kendall's tau of 0.47 to 0.84; one invalid reply with 12 objects | Answers are mostly close but rarely exact, so rank-based measures are more informative than exact match |
| **E4** JSON reliability | 10/10 valid both with the schema and with the prompt alone | For a short list this model follows the JSON instruction well; longer lists still need validation (E3) |

The samples are small, so these results are indicative rather than conclusive.
## Why this matters for my research

My proposed research builds an LLM agent that assesses the delivery risk of open issues from Jira history and returns a structured JSON assessment. This exercise is a small version of the same problems:

| Challenge in the research | How this repository addresses it |
|---|---|
| The agent's assessment must be machine-readable | Schema-constrained JSON, compared with the prompt alone (E4) |
| LLM outputs can change between runs | Results reported over repeated runs, with their spread (E1); one run, or results tuned on the same examples, can look better than they really are (bias-variance trade-off) |
| Prompts built from issue data list information in some order | Input-order sensitivity test (E2) |
| Ranking issues by risk is a ranking problem | Rank-based measures such as Kendall's tau (E3) |
| Well-known examples may be in a model's training data | Random object sets (E3), as the main study will use issues created after the model's training cut-off |
| Results must be reproducible | Every raw reply, the model digest and the Ollama version are recorded |

## Project structure

```text
llm-sort-by-weight/
├── sort_by_weight.py         # the program for the exercise
├── evaluate.py               # reliability evaluation: 4 experiments, writes a report
├── benchmark_items.json      # reference weights used by the evaluation
├── results/
│   ├── report.md             # my evaluation report
│   └── raw_results.csv       # every call, with the raw reply
├── test_sort_by_weight.py    # tests for the program
├── test_evaluate.py          # tests for the evaluation
├── fake_ollama.py            # tiny fake Ollama server used by the tests
└── .github/workflows/
    └── tests.yml             # runs the tests on every push
```

## Tests

```bash
python3 -m unittest -v
```

The 31 tests run **without Ollama**. Unit tests replace the LLM call with fixed replies (valid, invalid, wrongly ordered, duplicated), and integration tests run the real HTTP code against a small fake Ollama server. GitHub Actions runs them on every push, on Python 3.11 to 3.14 (they also pass on 3.9 and 3.10).

<details>
<summary><b>Setup from scratch</b></summary>

<br>

1. Install **Python 3.9 or later** from <https://www.python.org/downloads/>.
2. Install **Ollama** from <https://ollama.com/download> and open it (or run `ollama serve`).
3. Download a model (about 2 GB). On a slower computer, `llama3.2:1b` is smaller and faster.
   ```bash
   ollama pull llama3.2
   ```
4. Get the code and run it:
   ```bash
   git clone https://github.com/kaneezfatima8858/llm-sort-by-weight.git
   cd llm-sort-by-weight
   python3 sort_by_weight.py
   ```

</details>

<details>
<summary><b>Troubleshooting</b></summary>

<br>

| Message | What to do |
|---|---|
| `could not reach Ollama` | Start the Ollama app, or run `ollama serve` |
| `HTTP 404 ... not found` | Download the model: `ollama pull llama3.2` |
| `took too long to answer` | Try again, or use a smaller model such as `llama3.2:1b` |
| `python3` not found | On Windows, use `py` instead |

</details>

---

<div align="center">
<sub>Kaneez Fatima</sub>
</div>
