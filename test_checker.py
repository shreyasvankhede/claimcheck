import json
import unittest
from pathlib import Path

from bm25 import BM25
from checker import check_answer, check_context


def example(name):
    return (Path(__file__).parent / "examples" / name).read_text(encoding="utf-8")


def verdicts(report):
    return [claim["verdict"] for claim in report["claims"]]


class CheckerTests(unittest.TestCase):
    def test_examples_against_whole_document(self):
        expected = {
            "supported": ["supported", "supported"],
            "unsupported": ["unsupported", "unsupported"],
            "mixed": ["supported", "contradicted", "contradicted", "supported", "unsupported"],
        }
        for name, labels in expected.items():
            with self.subTest(name=name):
                report = check_answer(example("policy.txt"), example(name + ".txt"))
                self.assertEqual(verdicts(report), labels)
                self.assertEqual(report["faithfulness"], labels.count("supported") / len(labels))

    def test_chunks_do_not_inherit_facts_from_the_document(self):
        report = check_context(json.loads(example("chunks.json")), example("mixed.txt"))
        self.assertEqual(verdicts(report), [
            "supported", "contradicted", "contradicted", "unsupported", "unsupported"
        ])
        self.assertEqual(report["faithfulness"], 0.2)
        self.assertEqual(report["claims"][1]["evidence"], [
            {"id": "payments", "text": "Refunds take 5-7 business days."}
        ])
        self.assertEqual(report["claims"][3]["evidence"], [])

    def test_bm25_prefers_topic_then_exact_number(self):
        index = BM25([["return", "12", "day"], ["refund", "10", "day"], ["refund", "12", "day"]])
        self.assertEqual(index.rank(["refund", "12", "day"]), [2, 1, 0])

    def test_numbers_swapped_between_topics(self):
        chunks = [
            {"id": "r", "text": "Refunds take 10 days."},
            {"id": "d", "text": "Delivery takes 12 days."},
        ]
        report = check_context(chunks, "Refunds take 12 days. Delivery takes 10 days.")
        self.assertEqual(verdicts(report), ["contradicted", "contradicted"])
        self.assertEqual([r["evidence"][0]["id"] for r in report["claims"]], ["r", "d"])

    def test_numeric_rules(self):
        for policy, claim, expected in [
            ("5–7 business days", "5 to 7 business days", "supported"),
            ("5–7 business days", "6 business days", "unsupported"),
            ("5–7 business days", "10 business days", "contradicted"),
            ("5 business days", "5 days", "unsupported"),
            ("1 day", "24 hours", "supported"),
            ("10 days", "10 hours", "contradicted"),
            ("within 5 days", "within 10 days", "unsupported"),
            ("within 5 days", "10 days", "contradicted"),
        ]:
            with self.subTest(policy=policy, claim=claim):
                report = check_answer(f"Refunds take {policy}.", f"Refunds take {claim}.")
                self.assertEqual(verdicts(report), [expected])

    def test_prices_and_percentages(self):
        report = check_answer("Delivery costs $4.50. Tax is 10%.", "Delivery costs $4.05. Tax is 10%.")
        self.assertEqual(verdicts(report), ["contradicted", "supported"])

    def test_dropped_condition_and_invented_perk(self):
        report = check_answer(
            "Only unused items can be returned. We offer shipping.",
            "Items can be returned. We offer free shipping.",
        )
        self.assertEqual(verdicts(report), ["unsupported", "unsupported"])

    def test_word_order_modality_and_thresholds(self):
        for policy, answer in [
            ("Buyers pay sellers.", "Sellers pay buyers."),
            ("Refunds may take 10 days.", "Refunds take 10 days."),
            ("Orders over $50 ship free.", "Orders over $70 ship free."),
        ]:
            with self.subTest(policy=policy):
                self.assertEqual(verdicts(check_answer(policy, answer)), ["unsupported"])

    def test_explicit_denial(self):
        report = check_answer("No refunds are available.", "Refunds are available.")
        self.assertEqual(verdicts(report), ["contradicted"])

    def test_conflicting_sources_in_either_order(self):
        chunks = [
            {"id": "a", "text": "Shipping is refundable."},
            {"id": "b", "text": "Shipping is not refundable."},
        ]
        for order in [chunks, chunks[::-1]]:
            result = check_context(order, "Shipping is refundable.")["claims"][0]
            self.assertEqual(result["verdict"], "unsupported")
            self.assertEqual({e["id"] for e in result["evidence"]}, {"a", "b"})

    def test_empty_inputs(self):
        self.assertEqual(check_answer("Policy.", "  "), {"claims": [], "faithfulness": None})
        self.assertEqual(verdicts(check_context([], "Shipping is free.")), ["unsupported"])

    def test_invalid_chunks(self):
        repeated = {"id": "x", "text": "Shipping is free."}
        for chunks in [None, {}, [repeated, repeated], [{"text": "No ID"}], [{"id": "no text"}]]:
            with self.assertRaises(ValueError):
                check_context(chunks, "Shipping is free.")


if __name__ == "__main__":
    unittest.main()
