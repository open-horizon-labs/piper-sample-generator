import itertools as it
import unittest

from piper_sample_generator.__main__ import build_synthesis_schedule


class SpeakerCohortTest(unittest.TestCase):
    def test_speaker_ranges_are_disjoint(self):
        _, training = build_synthesis_schedule(
            0, 8, (0.2,), (1.0,), (0.667,), (0.8,), 231
        )
        _, testing = build_synthesis_schedule(
            8, 10, (0.2,), (1.0,), (0.667,), (0.8,), 231
        )

        training_speakers = set(it.chain.from_iterable(training))
        testing_speakers = set(it.chain.from_iterable(testing))
        self.assertEqual(training_speakers, set(range(8)))
        self.assertEqual(testing_speakers, {8, 9})
        self.assertTrue(training_speakers.isdisjoint(testing_speakers))

    def test_seed_shuffles_reproducibly(self):
        args = (0, 8, (0.2, 0.4), (0.8, 1.0), (0.55,), (0.8, 0.95))
        first = build_synthesis_schedule(*args, 231)
        second = build_synthesis_schedule(*args, 231)
        different = build_synthesis_schedule(*args, 232)

        self.assertEqual(first, second)
        self.assertNotEqual(first, different)
        self.assertEqual(set(first[0]), set(different[0]))
        self.assertEqual(set(first[1]), set(different[1]))


if __name__ == "__main__":
    unittest.main()
