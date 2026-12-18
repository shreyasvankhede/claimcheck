"""Run the public command from outside the project, using only temporary files."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("main.py")


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.answer = self.root / "answer with spaces.txt"
        self.answer.write_text("Delivery costs ₹45.", encoding="utf-8-sig")

    def run_cli(self, *args, expected_code=0):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args], cwd=self.root, timeout=10,
            capture_output=True, encoding="utf-8",
            # Regression: currency symbols used to crash redirected output on Windows.
            env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        )
        self.assertEqual(result.returncode, expected_code, result.stderr)
        if expected_code:
            self.assertIn("error:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(result.stdout)
        return result.stdout

    def test_demo_from_another_directory(self):
        demo = json.loads(self.run_cli("--json"))
        self.assertEqual(demo["document"]["faithfulness"], 0.4)
        self.assertEqual(demo["chunks"]["faithfulness"], 0.2)

    def test_document_with_bom_and_empty_answer(self):
        policy = self.root / "policy.txt"
        policy.write_text("Delivery costs ₹45.", encoding="utf-8-sig")
        args = ("--reference", policy, "--answer", self.answer)
        self.assertIn("[SUPPORTED] Delivery costs ₹45.", self.run_cli(*args))
        self.answer.write_text("", encoding="utf-8")
        self.assertIn("No claims to check.", self.run_cli(*args))
        self.assertEqual(json.loads(self.run_cli(*args, "--json")),
                         {"document": {"claims": [], "faithfulness": None}})

    def test_chunks_only_and_unicode_evidence(self):
        chunks = self.root / "chunks.json"
        source = {"id": "delivery-1", "text": "Delivery costs ₹50."}
        chunks.write_text(json.dumps([source], ensure_ascii=False), encoding="utf-8-sig")
        output = json.loads(self.run_cli("--chunks", chunks, "--answer", self.answer, "--json"))
        self.assertEqual(list(output), ["chunks"])
        claim = output["chunks"]["claims"][0]
        self.assertEqual(claim["verdict"], "contradicted")
        self.assertEqual(claim["evidence"], [source])

    def test_incomplete_or_conflicting_arguments(self):
        for args in [
            ("--reference", self.answer), ("--answer", self.answer),
            ("--reference", self.answer, "--chunks", self.answer, "--answer", self.answer),
            ("--reference", "missing.txt", "--answer", self.answer),
        ]:
            with self.subTest(args=args):
                self.run_cli(*args, expected_code=2)

    def test_bad_input_files(self):
        chunks = self.root / "chunks.json"
        for content in [b"{", b"null", b"{}", b"[42]", b"\xff\xff"]:
            with self.subTest(content=content):
                chunks.write_bytes(content)
                self.run_cli("--chunks", chunks, "--answer", self.answer, "--json", expected_code=2)
