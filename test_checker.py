import json
import unittest
from itertools import permutations, product
from pathlib import Path

from bm25 import BM25
from checker import check_answer, check_context, split_claims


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

    def test_invalid_input_types(self):
        for value in [None, True, 0, [], {}]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    check_answer(value, "Shipping is free.")
                with self.assertRaises(ValueError):
                    check_context([], value)
                with self.assertRaises(ValueError):
                    check_context([{"id": "a", "text": value}], "")
        for chunk_id in ["", "  ", 1, None]:
            with self.assertRaises(ValueError):
                check_context([{"id": chunk_id, "text": ""}], "")

    def test_listing_and_non_claims(self):
        answer = "1. Is shipping free?\r\n2. Delivery costs $4.50; 3) Returns are free!\n ...\n"
        self.assertEqual(list(split_claims(answer)), ["Delivery costs $4.50", "Returns are free!"])
        self.assertIsNone(check_answer("Is delivery free?", "Is delivery free?")["faithfulness"])
        self.assertEqual(verdicts(check_answer("Shipping is free?", "Shipping is free.")), ["unsupported"])

    def test_compound_subjects_and_conditions_stay_together(self):
        for text in [
            "Shipping and handling are free.",
            "Shipping is free and is refundable.",
            "Returns take 5 days and cost $5.",
            "If you return an item and a receipt is present, shipping is free.",
            "Shipping is free and pickup is free only for members.",
            "Refunds take between 5 and 7 days.",
        ]:
            self.assertEqual(list(split_claims(text)), [text])
        self.assertEqual(verdicts(check_answer(
            "Shipping is free and pickup is free only for members.", "Shipping is free."
        )), ["unsupported"])

    def test_long_whitespace_and_contractions(self):
        answer = "Delivery" + " " * 10000 + "isn't free, but returns are free."
        policy = "Delivery is free. Returns are free."
        self.assertEqual(verdicts(check_answer(policy, answer)), ["contradicted", "supported"])

    def test_roles_qualifiers_and_ambiguous_negation(self):
        for source, answer in [
            ("You pay a fee.", "We pay a fee."),
            ("We refund customers.", "Customers refund you."),
            ("Shipping is not free.", "Shipping is not not free."),
            ("Delivery costs $50.", "Delivery costs <$50."),
            ("Delivery costs $50.", "Delivery costs >$50."),
            ("Delivery costs <=$50.", "Delivery costs <$50."),
            ("Shipping is free if you spend $100.", "Shipping is free if you spend $110."),
            ("Refunds take 7-5 days.", "Refunds take 7-5 days."),
        ]:
            with self.subTest(answer=answer):
                self.assertEqual(verdicts(check_answer(source, answer)), ["unsupported"])

    def test_normalization_and_negative_numbers(self):
        for source, answer, expected in [
            ("A fee of $1,000 applies.", "A fee of $ 1000.00 applies.", "supported"),
            ("Tax is 10%.", "Tax is 10 percent.", "supported"),
            ("The fee is $10.", "The fee is -$10.", "contradicted"),
            ("The fee is $10.", "The fee is $-10.", "contradicted"),
            ("The fee is $0.50.", "The fee is $.5.", "supported"),
            ("The fee is $5.", "The fee is $.5.", "contradicted"),
            ("Shipping will be free.", "Shipping won’t be free.", "contradicted"),
            ("Shipping is non‑refundable.", "SHIPPING IS REFUNDABLE!", "contradicted"),
            ("Delivery takes 3 days.", "Delivery takes at least 5 days.", "contradicted"),
            ("Delivery takes 3 days.", "Delivery takes up to 5 days.", "unsupported"),
            ("Delivery takes within 5 days.", "Delivery takes within  5 DAYS.", "supported"),
        ]:
            with self.subTest(source=source, answer=answer):
                self.assertEqual(verdicts(check_answer(source, answer)), [expected])

    def test_all_small_closed_ranges(self):
        # Independent oracle: compare the sets of days represented by each range.
        intervals = {}
        for start in range(6):
            for end in range(start, 6):
                label = str(start) if start == end else f"{start}-{end}"
                intervals[f"Refunds take {label} days."] = set(range(start, end + 1))
        for source, answer in product(intervals, repeat=2):
            left, right = intervals[source], intervals[answer]
            expected = "unsupported"
            if left == right:
                expected = "supported"
            elif left.isdisjoint(right):
                expected = "contradicted"
            with self.subTest(source=source, answer=answer):
                self.assertEqual(verdicts(check_answer(source, answer)), [expected])

    def test_order_duplicates_and_irrelevant_context(self):
        chunks = [
            {"id": "a", "text": "Delivery takes 3 days."},
            {"id": "b", "text": "Refunds take 7 days."},
            {"id": "c", "text": "Refunds take 7 days."},
            {"id": "d", "text": ""},
        ]
        answer = "Refunds take 3 days. Delivery takes 3 days. Pickup is free."
        for order in permutations(chunks):
            report = check_context(list(order), answer)
            self.assertEqual(verdicts(report), ["contradicted", "supported", "unsupported"])
            self.assertEqual(report["faithfulness"], 1 / 3)
            self.assertIn(report["claims"][0]["evidence"][0]["id"], {"b", "c"})
            self.assertEqual(report["claims"][1]["evidence"][0]["id"], "a")
            document = "\n".join(chunk["text"] for chunk in order)
            self.assertEqual(verdicts(check_answer(document, answer)), verdicts(report))

    def test_bm25_empty_ties_and_length_normalization(self):
        self.assertEqual(BM25([]).rank(["refund"]), [])
        self.assertEqual(BM25([[], []]).rank(["refund"]), [])
        index = BM25([["refund", "other"], ["refund"], ["refund"], []])
        self.assertEqual(index.rank([]), [])
        self.assertEqual(index.rank(["unrelated"]), [])
        self.assertEqual(index.rank(["refund", "refund"]), [1, 2, 0])

    def test_numeric_conflicts_do_not_depend_on_ranking(self):
        chunks = [
            {"id": "new", "text": "Delivery takes 3 days."},
            {"id": "old", "text": "Delivery takes 7 days."},
            {"id": "other", "text": "Refunds take 3 days."},
        ]
        for order in permutations(chunks):
            claim = check_context(list(order), "Delivery takes 3 days.")["claims"][0]
            self.assertEqual(claim["verdict"], "unsupported")
            self.assertEqual({item["id"] for item in claim["evidence"]}, {"new", "old"})

    def test_boundaries_and_mixed_units(self):
        for policy, answer, expected in [
            ("5-7 days", "7-8 days", "unsupported"),
            ("5-7 days", "8-9 days", "contradicted"),
            ("0 days", "0 hours", "supported"),
            ("1.5 days", "36 hours", "supported"),
            ("2 business days", "48 hours", "unsupported"),
            ("2 days", "at most 2 days", "unsupported"),
        ]:
            with self.subTest(policy=policy, answer=answer):
                report = check_answer(f"Delivery takes {policy}.", f"Delivery takes {answer}.")
                self.assertEqual(verdicts(report), [expected])


if __name__ == "__main__":
    unittest.main()
