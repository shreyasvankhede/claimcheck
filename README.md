# ClaimCheck

ClaimCheck checks each claim in a support answer against a policy document or the exact chunks sent to a language model. It runs locally with Python 3.10+ and the standard library.

## Try it

From the project directory, run the demo.

```sh
python main.py
```

The demo checks [one answer](examples/mixed.txt) twice. Watch what happens to **“Store pickup is free.”** The [full policy](examples/policy.txt) mentions free pickup, but the [retrieved chunks](examples/chunks.json) omit that sentence.

![Chunk report with one supported claim, two contradictions and two unsupported claims, including free store pickup](docs/screenshots/chunks.png)

<details>
<summary>Compare the full policy report</summary>

![Full document report showing that free store pickup is supported, raising the supported share to 40%](docs/screenshots/document.png)

</details>

The screenshots show captured command output with highlighting added for readability. The CLI prints plain text or JSON.

| Claim | Full policy | Retrieved chunks |
| --- | --- | --- |
| You can return unused products within 30 days. | Supported | Supported |
| Refunds take 10 business days. | Contradicted | Contradicted |
| Shipping charges are refundable. | Contradicted | Contradicted |
| Store pickup is free. | Supported | Unsupported |
| We offer free home delivery. | Unsupported | Unsupported |
| **Supported share** | **2/5 (40%)** | **1/5 (20%)** |

The pickup claim shows why the input matters. A reviewer with the full policy can verify it. Someone with only the retrieved text cannot establish it. That difference is a reason to inspect retrieval, but it cannot tell us how the model produced the answer.

## Check your own files

Use UTF-8 text files for the answer and policy. Pick one source per run. Add `--json` to either command for machine-readable output.

```sh
python main.py --reference examples/policy.txt --answer examples/supported.txt
python main.py --chunks examples/chunks.json --answer examples/mixed.txt --json
```

### Inspect a verdict

Run `python main.py --json` to get both demo reports. The second claim in `chunks.claims` cites the `payments` chunk and quotes the sentence that contradicts the answer.

![JSON evidence for the 10-day refund claim, contradicted by 5–7 business days in the payments chunk](docs/screenshots/json.png)

### Use the Python functions

For a RAG pipeline, pass the chunks that actually reached the model, including any truncation. Each needs a unique string ID and a text field. Both functions return the same report format.

```python
from checker import check_answer, check_context

answer = "Refunds take 12 days."
policy = "Refunds take 10 days. Delivery takes 12 days."
chunks = [
    {"id": "refunds", "text": "Refunds take 10 days."},
    {"id": "delivery", "text": "Delivery takes 12 days."},
]

print(check_answer(policy, answer))
print(check_context(chunks, answer)["claims"][0])
```

The second call returns this result, shown as JSON.

```json
{
  "claim": "Refunds take 12 days.",
  "verdict": "contradicted",
  "reason": "Claim says 12 days, evidence says 10 days.",
  "evidence": [{"id": "refunds", "text": "Refunds take 10 days."}]
}
```

## Code walkthrough

| File | What to follow |
| --- | --- |
| [main.py](main.py) | `main()` reads the files and chooses the input mode. `print_report()` formats the result. |
| [checker.py](checker.py) | `check_answer()` wraps the full policy in one chunk. `check_context()` parses the evidence, builds one index and calls `verify()` for each claim. |
| [bm25.py](bm25.py) | `BM25.__init__()` calculates term weights once per report. `rank()` returns the indexes of candidate statements in relevance order. |
| [examples/](examples/) | One policy, a subset of its text as chunks, and three answers to run against either source. |
| [test_checker.py](test_checker.py) and [test_cli.py](test_cli.py) | The first tests the verification rules. The second runs the CLI as a separate process. |

### Follow a claim through the checker

1. **Split the text.** [checker.py](checker.py) splits both inputs at sentence boundaries, newlines and some simple conjunctions. It skips questions ending in `?` and punctuation-only fragments. It keeps statements with words like “if” or “unless” together to avoid losing a shared condition. A full document gets the ID `document`.
2. **Normalize each statement.** The parser maps a few common variants like `items` and `products` to the same word. It records negation, numeric ranges, units, percentages and prices separately.
3. **Rank evidence.** [bm25.py](bm25.py) scores each evidence statement using BM25. Rare words carry more weight, repeated words have diminishing impact and statement length affects the score. The first score excludes numbers. The full score breaks ties. In the example above, the refund sentence ranks ahead of delivery even though delivery contains the exact number 12.
4. **Check the facts.** For these small inputs the checker examines all candidates with a shared term. It requires matching normalized words in order, then compares polarity and amounts. A matching statement supports the claim. Opposite polarity or disjoint comparable amounts contradict it. If neither rule applies, or sources both support and contradict the claim, the verdict is unsupported. The report includes the closest relevant text when available.
5. **Summarize.** `faithfulness` is the fraction of extracted claims marked supported. An empty answer gets `null`. The score measures agreement under these rules and gives every claim equal weight.

<details>
<summary>Why rank by topic first? See the BM25 scores for the 12-day example.</summary>

For “Refunds take 12 days,” the full query contains `refund`, `12` and `day`. The topic query drops `12`. With just the two statements in the Python example, the full scores tie.

| Evidence | Topic score | Full score |
| --- | ---: | ---: |
| Refunds take 10 days. | 0.8755 | 0.8755 |
| Delivery takes 12 days. | 0.1823 | 0.8755 |

The topic score puts the refund sentence first. Then `compare()` checks the normalized terms and amounts. The refund sentence contradicts the claim because 10 and 12 days are disjoint. The delivery sentence has the wrong subject and cannot support the claim. These scores rank evidence and have no role in the faithfulness percentage.

</details>

## Tests and trade-offs

```sh
python -m unittest
```

![Python unittest summary showing all 28 tests passed](docs/screenshots/tests.png)

Add `-v` to see individual test names.

The [checker tests](test_checker.py) cover the [supported](examples/supported.txt), [unsupported](examples/unsupported.txt) and [mixed](examples/mixed.txt) examples. They also compare all 441 pairs of whole-day intervals with endpoints from 0 through 5 using sets of days as an independent check. A separate test reorders four chunks in all 24 possible ways to check that duplicates and input order leave the verdicts unchanged.

The [CLI tests](test_cli.py) run the program from a temporary directory. They exercise both source modes, Unicode currency symbols, JSON output, empty answers, missing files and malformed input.

One mistake surfaced during testing. A first version treated every different amount as a contradiction. If the policy says **5–7 business days**, a claim of **6 business days** is possible, but the policy never promises exactly six. The checker now marks six as unsupported and ten as contradicted.

This is a conservative English-language baseline. A valid paraphrase such as “Delivery is complimentary” can miss “Shipping is free.” The checker can also misread the scope of a negation, mistake a numeric identifier for an amount or miss evidence spread across sentences. It evaluates only stated claims, so a high score says nothing about omitted facts.

**What I would change next** is to collect labeled paraphrases and near misses, then test whether a more flexible matching rule catches valid paraphrases without increasing the number of false claims marked supported.

## AI assistance

Codex helped plan and implement the checker, write the fictional examples and run the tests. The design evolved from whole-document checking to a second mode for retrieved context, with BM25 for ranking and deterministic rules for verdicts.
