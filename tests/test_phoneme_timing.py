import unittest
from unittest.mock import patch

import torch

from piper_sample_generator.__main__ import (
    build_phoneme_timing,
    get_phoneme_trace,
    get_phonemes,
    generate_samples,
    generate_samples_onnx,
)


class FakePhonemizer:
    def phonemize(self, _voice, _text):
        return [["h", "aɪ", "ˈf"]]


class PhonemeTimingTest(unittest.TestCase):
    def config(self):
        return {
            "phoneme_id_map": {
                "^": [10],
                "_": [0],
                "h": [3],
                "aɪ": [4],
                "ˈf": [5],
                "$": [11],
            }
        }

    def test_trace_preserves_tokens_ids_separators_and_stress(self):
        with patch("piper_sample_generator.__main__._PHONEMIZER", FakePhonemizer()):
            trace = get_phoneme_trace("en", self.config(), "hi-fi")
            ids = get_phonemes("en", self.config(), "hi-fi")

        self.assertEqual(ids, [10, 0, 3, 0, 4, 0, 5, 0, 11])
        self.assertEqual(
            [entry["model_id"] for entry in trace],
            [10, 0, 3, 0, 4, 0, 5, 0, 11],
        )
        self.assertEqual(
            [entry["kind"] for entry in trace],
            [
                "boundary",
                "separator",
                "phoneme",
                "separator",
                "phoneme",
                "separator",
                "phoneme",
                "separator",
                "boundary",
            ],
        )
        stressed = trace[6]
        self.assertEqual(stressed["phoneme"], "ˈf")
        self.assertEqual(stressed["phoneme_base"], "f")
        self.assertEqual(stressed["stress"], "primary")

    def test_timing_uses_returned_durations_as_half_open_sample_offsets(self):
        trace = [
            {"kind": "phoneme", "token": "h", "model_id": 3},
            {"kind": "separator", "token": "_", "model_id": 0},
            {"kind": "phoneme", "token": "aɪ", "model_id": 4},
        ]
        timing = build_phoneme_timing(trace, torch.tensor([2.0, 3.0, 5.0]), 1000)
        self.assertEqual(timing["sample_rate"], 1000)
        self.assertEqual(timing["total_samples"], 10)
        self.assertEqual(
            [(item["start_sample"], item["end_sample"]) for item in timing["tokens"]],
            [(0, 2), (2, 5), (5, 10)],
        )
        self.assertEqual(timing["tokens"][2]["start_s"], 0.005)
        self.assertEqual(timing["tokens"][2]["end_s"], 0.01)

    def test_timing_fails_closed_on_length_or_non_sample_duration(self):
        trace = [{"kind": "phoneme", "token": "h", "model_id": 3}]
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            build_phoneme_timing(trace, torch.tensor([1.0, 2.0]), 22050)
        with self.assertRaisesRegex(ValueError, "whole samples"):
            build_phoneme_timing(trace, torch.tensor([1.5]), 22050)

    def test_opt_in_requires_metadata_and_is_not_supported_by_onnx_path(self):
        with self.assertRaisesRegex(ValueError, "requires metadata_file"):
            generate_samples([], "/tmp/output", "/tmp/model.pt", phoneme_timing=True)
        with self.assertRaisesRegex(ValueError, r"only supported for \.pt"):
            generate_samples_onnx(
                [], "/tmp/output", "/tmp/model.onnx", phoneme_timing=True
            )


if __name__ == "__main__":
    unittest.main()
