"""Fast contracts for the V6 accepted-dataset adapter; no audio decoding/training."""
from __future__ import annotations

from collections import Counter
import unittest

from recall_head_v6_data import deduplicate, plan, split_unique_rows, training_category


def row(digest: str, label: int, category: str, source: str, clip: str) -> dict:
    return {
        "bytes": 1,
        "category": category,
        "clip_id": clip,
        "label": label,
        "relative_path": f"{'positive' if label else 'negative'}/{clip}.wav",
        "selection_status": "test",
        "sha256": digest,
        "source_corpus": source,
    }


class RecallHeadV6DataTests(unittest.TestCase):
    def test_category_mapping(self):
        self.assertEqual(training_category(row("a" * 64, 1, "positive", "x", "p")), "positive")
        self.assertEqual(
            training_category(row("b" * 64, 0, "ordinary_synthesized_speech", "x", "s")),
            "speech",
        )
        self.assertEqual(training_category(row("c" * 64, 0, "critical_name", "x", "n")), "adversarial")

    def test_dedup_rejects_cross_label_conflict(self):
        rows = [
            row("d" * 64, 0, "critical_name", "azure", "a"),
            row("d" * 64, 1, "positive", "azure", "b"),
        ]
        with self.assertRaises(ValueError):
            deduplicate(rows)

    def test_packaged_plan_is_stable_deduplicated_and_disjoint(self):
        first, first_summary = plan()
        second, second_summary = plan()
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(first_summary["deduplication"]["unique_audio_sha256"], 54_597)
        self.assertEqual(first_summary["deduplication"]["duplicate_hash_groups"], 78)
        self.assertEqual(first_summary["deduplication"]["duplicate_extra_rows"], 194)
        self.assertEqual(len(first), 54_597)
        self.assertEqual(len({item["sha256"] for item in first}), len(first))
        fit = {item["sha256"] for item in first if item["role"] == "fit"}
        development = {
            item["sha256"] for item in first if item["role"] == "development"
        }
        self.assertFalse(fit & development)
        self.assertEqual((len(fit), len(development)), (43_677, 10_920))
        personal = [item for item in first if item["source_corpus"] == "personal"]
        counts = Counter((item["role"], item["category"]) for item in personal)
        for phrase in ("hey_tia", "hey_kia", "hey_chia", "hey_pia", "hey_dia"):
            self.assertEqual(counts["fit", phrase], 20)
            self.assertEqual(counts["development", phrase], 5)


if __name__ == "__main__":
    unittest.main()
