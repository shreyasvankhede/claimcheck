"""Check short English policy claims against supplied evidence only."""

import re
from dataclasses import dataclass, field
from decimal import Decimal

from bm25 import BM25


CLAUSE = re.compile(r"\S\s+(?:is|are|can|must|will|takes?|costs?|offers?|requires?)(?:n['’]t)?\b", re.I)
CONDITION = re.compile(r"\b(?:if|unless|only|when|except|provided|without)\b", re.I)


def split_claims(text):
    """Keep compound subjects and shared conditions in a single statement."""
    for line in re.split(r"[;\r\n]+", text):
        line = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", line)
        for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
            if not re.search(r"\w", sentence) or sentence.endswith("?"):
                continue
            # Only try at the start of a whitespace run, even in padded text.
            parts = re.split(r"(?<!\s),?\s+(?:and|but)\s+", sentence, flags=re.I)
            if not CONDITION.search(sentence) and all(CLAUSE.search(p) for p in parts):
                yield from parts
            else:
                yield sentence


IGNORE = set("a an the are is be been was were "
             "do does of for in take takes processed processing".split())
ALIASES = {
    "you": "customer", "customers": "customer",
    "refunds": "refund", "returns": "return", "returned": "return",
    "products": "product", "items": "product", "item": "product",
    "charges": "charge", "fees": "fee", "receipts": "receipt",
    "required": "require", "requires": "require", "needed": "require",
}
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
MEASURE = re.compile(
    r"(?P<bound>within |up to |at most |at least )?"
    rf"(?P<currency>[$€£₹])?(?P<low>-?{NUMBER})"
    rf"(?:\s*(?:-|–|—|to)\s*(?P<high>{NUMBER}))?"
    r"(?:\s*(?P<unit>%|(?:business |calendar )?(?:day|hour|week|month|year)s?\b))?"
)


@dataclass(frozen=True)
class Amount:
    low: Decimal
    high: Decimal
    unit: str
    label: str = field(compare=False)

    def conflicts(self, other):
        return self.unit == other.unit and (self.high < other.low or other.high < self.low)


@dataclass(frozen=True)
class Fact:
    text: str
    words: tuple[str, ...]
    negations: int
    values: tuple[Amount, ...]
    terms: tuple[str, ...]


def normalize(text):
    clean = " ".join(text.lower().split()).replace("’", "'")
    clean = re.sub(r"[‑‐−]", "-", clean)
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", clean)
    clean = re.sub(r"(-?)\s*([$€£₹])\s*(?=[\d.])", r" \2\1", clean)
    clean = re.sub(r"(?<=\d) percent\b", "%", clean)
    clean = clean.replace("won't", "will not")
    clean = re.sub(r"\b(?:cannot|can't)\b", "can not", clean)
    clean = re.sub(r"\b(?:don't|doesn't|isn't|aren't|never|no)\b", "not", clean)
    clean = re.sub(r"\bnon[- ]", "not ", clean)
    return re.sub(r"\bshipping (?:fees?|charges?)\b", "shipping", clean)


def parse(text):
    clean = normalize(text)
    values, numeric_terms = [], []
    for match in MEASURE.finditer(clean):
        bound, currency, low, high, unit = match.groups()
        unit = currency or (unit or "").rstrip("s")
        numeric_terms.append(low)
        if high:
            numeric_terms.append(high)
        if unit:
            numeric_terms.append(unit)
        start, end = Decimal(low), Decimal(high or low)
        if bound == "at least ":
            end = Decimal("Infinity")
        elif bound and not high:
            start = Decimal(0)
        if unit == "day":
            start, end, unit = start * 24, end * 24, "hour"
        values.append(Amount(start, end, unit, match.group()))
    tokens = re.findall(r"\w+|[<>≤≥]=?", MEASURE.sub(" ", clean))
    words = tuple(ALIASES.get(t, t) for t in tokens if t not in IGNORE and t != "not")
    return Fact(text, words, tokens.count("not"), tuple(values), words + tuple(numeric_terms))


def compare(claim, source):
    """Return a decision only for closely aligned statements."""
    if not claim.words or claim.words != source.words:
        return None
    if max(claim.negations, source.negations) > 1:
        return None
    if any(value.high < value.low for value in claim.values + source.values):
        return None
    if claim.values != source.values:
        # Different thresholds can both hold, e.g. free shipping over $50 and over $70.
        if CONDITION.search(claim.text) or re.search(r"[<>≤≥]", claim.text):
            return None
        if {"over", "under", "above", "below", "than", "minimum", "maximum"} & set(claim.words):
            return None
        if (len(claim.values) == len(source.values) == 1
                and not (claim.negations or source.negations)
                and claim.values[0].conflicts(source.values[0])):
            claimed = claim.values[0].label
            stated = source.values[0].label
            return "contradicted", f"Claim says {claimed}, evidence says {stated}."
        return None
    if claim.negations != source.negations:
        return "contradicted", "The claim reverses the policy's negation."
    return "supported", "The policy terms, values and polarity match."


def verify(claim, sources, index):
    ranked = index.rank(claim.terms)
    matches = {}
    for i in ranked:
        chunk_id, source = sources[i]
        decision = compare(claim, source)
        if decision:
            verdict, reason = decision
            matches.setdefault(verdict, (reason, {"id": chunk_id, "text": source.text}))

    evidence = [item for _, item in matches.values()]
    if len(matches) == 1:
        verdict, (reason, _) = next(iter(matches.items()))
    elif matches:
        verdict, reason = "unsupported", "The supplied evidence conflicts."
    else:
        verdict, reason = "unsupported", "No matching statement in the supplied context."
        for i in ranked:
            chunk_id, closest = sources[i]
            if set(claim.words).intersection(closest.words) - {"free", "only", "require"}:
                evidence.append({"id": chunk_id, "text": closest.text})
                reason = "The closest statement does not establish all the same details."
                break
    return {"claim": claim.text, "verdict": verdict, "reason": reason, "evidence": evidence}


def check_context(chunks, answer):
    """Accept a list of {id, text} chunks in the order sent to the model."""
    if not isinstance(chunks, list):
        raise ValueError("Expected a JSON array of chunks.")
    if not isinstance(answer, str):
        raise ValueError("Expected an answer string.")
    sources = []
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
            raise ValueError("Each chunk needs an id and a text string.")
        chunk_id = chunk.get("id")
        if not isinstance(chunk_id, str) or not chunk_id.strip() or chunk_id in ids:
            raise ValueError("Chunk IDs must be unique, nonempty strings.")
        ids.add(chunk_id)
        sources.extend((chunk_id, parse(s)) for s in split_claims(chunk["text"]))
    index = BM25(fact.terms for _, fact in sources)
    results = [verify(parse(s), sources, index) for s in split_claims(answer)]
    supported = sum(r["verdict"] == "supported" for r in results)
    return {"claims": results, "faithfulness": supported / len(results) if results else None}


def check_answer(reference, answer):
    """Evaluate the full document using the same rules as retrieved context."""
    return check_context([{"id": "document", "text": reference}], answer)
