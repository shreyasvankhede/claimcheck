"""Small in-memory Okapi BM25 index for a single request."""

from collections import Counter
from math import log1p


class BM25:
    def __init__(self, documents):
        self.counts = [Counter(tokens) for tokens in documents]
        n = len(self.counts)
        average = sum(c.total() for c in self.counts) / n if n else 0
        frequencies = Counter(term for c in self.counts for term in c)
        self.idf = {
            term: log1p((n - df + 0.5) / (df + 0.5))
            for term, df in frequencies.items()
        }
        k1, b = 1.5, 0.75
        self.weights = []
        for counts in self.counts:
            length_penalty = k1 * (1 - b + b * counts.total() / (average or 1))
            self.weights.append({
                term: self.idf[term] * tf * (k1 + 1) / (tf + length_penalty)
                for term, tf in counts.items()
            })

    def rank(self, terms):
        """Rank by text overlap first, using exact numbers to break ties."""
        full = set(terms)
        topic = {term for term in full if not term.lstrip("-.")[:1].isdigit()}
        scores = []
        for index, weights in enumerate(self.weights):
            shared = full.intersection(weights)
            if shared:
                subject_score = sum(weights[t] for t in sorted(shared & topic))
                full_score = sum(weights[t] for t in sorted(shared))
                scores.append((index, subject_score, full_score))
        scores.sort(key=lambda row: row[1:], reverse=True)
        return [index for index, _, _ in scores]
