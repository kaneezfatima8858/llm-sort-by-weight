# Evaluation report: sorting objects by weight with an LLM

## Set-up

- Date: 2026-11-29 21:13 GMT
- Ollama version: 0.40.19
- Model: `llama3.2` (digest: a80c4f17acd5, parameters: 3.2B, quantisation: Q4_K_M)
- Python 3.15.2 on Darwin 24.6.0
- Command: `python3 evaluate.py`
- Settings: 10 runs per condition (E1, E4), 5 random sets per list length (E3), list lengths 3, 5, 8, 12, seed 42
- Each call is a single attempt with no retries. Every call is logged in `raw_results.csv`.

## Key observations

- Repeatability: at temperature 0, 10/10 runs gave the correct order, with 1 distinct ordering(s); at temperature 0.8, 10/10 were correct, with 1 distinct ordering(s).
- Input order: over 6 input orders the model gave 3 distinct answer(s), and 2/6 were correct. The answer changed with the input order.
- List length: exact-order accuracy was 1/5 (20%) with 3 objects and 0/5 (0%) with 12 objects; mean Kendall's tau went from 0.47 to 0.73.
- JSON: 10/10 (100%) of replies were valid with the schema, against 10/10 (100%) with the prompt alone.

## E1. Repeatability

The exercise prompt (pencil, book, paperclip) is sent several times. At temperature 0 the model should give the same answer every time; a higher temperature adds randomness, so the spread of answers (run-to-run variance) shows how much a single run can be trusted.

| Model | Condition | Valid JSON | Correct order | Distinct orderings | Mean latency (s) |
|---|---|---|---|---|---|
| llama3.2 | temperature 0 | 10/10 (100%) | 10/10 (100%) | 1 | 0.60 |
| llama3.2 | temperature 0.8 | 10/10 (100%) | 10/10 (100%) | 1 | 0.63 |

## E2. Input-order sensitivity

The same three objects are given in all six possible orders. A reliable model should give the same, correct answer whatever order the objects are listed in.

| Model | Input orders | Valid JSON | Correct order | Distinct answers |
|---|---|---|---|---|
| llama3.2 | 6 | 6/6 (100%) | 2/6 (33%) | 3 |

## E3. List length

Random sets of objects with known reference weights (see `benchmark_items.json`) are listed in random order. Exact order is strict (one swap counts as wrong), so Kendall's tau and pairwise accuracy show how close the answers were.

| Model | List length | Valid JSON | Exact order | Mean Kendall's tau | Pairwise accuracy |
|---|---|---|---|---|---|
| llama3.2 | 3 objects | 5/5 (100%) | 1/5 (20%) | 0.47 | 0.73 |
| llama3.2 | 5 objects | 5/5 (100%) | 2/5 (40%) | 0.84 | 0.92 |
| llama3.2 | 8 objects | 5/5 (100%) | 1/5 (20%) | 0.67 | 0.84 |
| llama3.2 | 12 objects | 4/5 (80%) | 0/5 (0%) | 0.73 | 0.87 |

## E4. JSON reliability

At temperature 0.8, replies are requested either with Ollama's `format` option (a JSON schema that constrains the output) or with the prompt alone. A reply is valid only if it parses as JSON and lists each object exactly once.

| Model | Output mode | Valid JSON | Correct order |
|---|---|---|---|
| llama3.2 | schema-constrained | 10/10 (100%) | 10/10 (100%) |
| llama3.2 | prompt only | 10/10 (100%) | 10/10 (100%) |

## Notes and limitations

- The samples are small, so the numbers are indicative rather than conclusive.
- Reference weights are typical values, chosen to be far apart so the correct order is clear.
- Temperature 0 makes answers consistent on one machine, but results can still change with the model version, hardware or Ollama version, which is why these are recorded above.
- The pencil, book and paperclip example is well known and may appear in a model's training data; E3 uses random sets partly to reduce this effect.
