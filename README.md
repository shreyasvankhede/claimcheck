# ClaimCheck

ClaimCheck checks each claim in a support answer against a policy document or the exact chunks sent to a language model. It runs locally with Python 3.10+ and the standard library.

## Try it

From the project directory, run the demo.

```sh
python main.py
```

The demo checks [one answer](examples/mixed.txt) twice. The [full policy](examples/policy.txt) mentions free store pickup. The [retrieved chunks](examples/chunks.json) omit that sentence.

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

## How it works

1. **Split the text.** [checker.py](checker.py) splits both inputs at sentence boundaries, newlines and some simple conjunctions. It skips questions ending in `?` and punctuation-only fragments. It keeps statements with words like “if” or “unless” together to avoid losing a shared condition. A full document gets the ID `document`.
2. **Normalize each statement.** The parser maps a few common variants like `items` and `products` to the same word. It records negation, numeric ranges, units, percentages and prices separately.
3. **Rank evidence.** [bm25.py](bm25.py) scores each evidence statement using BM25. Rare words carry more weight, repeated words have diminishing impact and statement length affects the score. The first score excludes numbers. The full score breaks ties. In the example above, the refund sentence ranks ahead of delivery even though delivery contains the exact number 12.
4. **Check the facts.** For these small inputs the checker examines all candidates with a shared term. It requires matching normalized words in order, then compares polarity and amounts. A matching statement supports the claim. Opposite polarity or disjoint comparable amounts contradict it. If neither rule applies, or sources both support and contradict the claim, the verdict is unsupported. The report includes the closest relevant text when available.
5. **Summarize.** `faithfulness` is the fraction of extracted claims marked supported. An empty answer gets `null`. The score measures agreement under these rules and gives every claim equal weight.

## Tests and trade-offs

```sh
python -m unittest -v
```

The [checker tests](test_checker.py) cover the [supported](examples/supported.txt), [unsupported](examples/unsupported.txt) and [mixed](examples/mixed.txt) examples. They also compare all 441 pairs of whole-day intervals with endpoints from 0 through 5 using sets of days as an independent check. A separate test reorders four chunks in all 24 possible ways to check that duplicates and input order leave the verdicts unchanged.

The [CLI tests](test_cli.py) run the program from a temporary directory. They exercise both source modes, Unicode currency symbols, JSON output, empty answers, missing files and malformed input.

One mistake surfaced during testing. A first version treated every different amount as a contradiction. If the policy says **5–7 business days**, a claim of **6 business days** is possible, but the policy never promises exactly six. The checker now marks six as unsupported and ten as contradicted.

This is a conservative English-language baseline. A valid paraphrase such as “Delivery is complimentary” can miss “Shipping is free.” The checker can also misread the scope of a negation, mistake a numeric identifier for an amount or miss evidence spread across sentences. It evaluates only stated claims, so a high score says nothing about omitted facts.

**What I would change next** is to collect labeled paraphrases and near misses, then test whether a more flexible matching rule catches valid paraphrases without increasing the number of false claims marked supported.

## AI assistance

Codex helped plan and implement the checker, write the fictional examples and run the tests. The design evolved from whole-document checking to a second mode for retrieved context, with BM25 for ranking and deterministic rules for verdicts.
