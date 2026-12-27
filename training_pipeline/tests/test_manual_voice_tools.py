"""Meaningful persistence and signal-processing checks; never opens a microphone."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from manual_voice_tools import Session, checked_path, latest_unfinished, model_audio, quality, score_clip


class ManualVoiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hey_tia_recorder_test_")
        self.parent = Path(self.temp.name)
        self.session = Session.create(self.parent, clips=2)
        self.audio = (.1 * np.sin(2 * np.pi * 440 * np.arange(44100) / 44100)).astype(np.float32)

    def tearDown(self):
        self.session.release()
        self.temp.cleanup()

    def save(self, phrase="Hey Tia", replaces=None):
        return self.session.save_take(self.audio, 44100, phrase,
                                      {"name": "test fixture, not a microphone"}, "test", replaces=replaces)

    def test_save_resume_labels_and_exact_raw_audio(self):
        positive, negative = self.save(), self.save("Hey Kia")
        resumed = Session(self.session.folder)
        self.assertEqual(resumed.counts, {"Hey Tia": 1, "Hey Kia": 1})
        self.assertEqual([positive["label"], negative["label"]], [1, 0])
        raw, rate = sf.read(self.session.folder / positive["raw_path"], dtype="float32")
        self.assertEqual(rate, 44100)
        np.testing.assert_array_equal(raw, self.audio)
        pcm, rate = sf.read(self.session.folder / positive["path"], dtype="int16")
        self.assertEqual(rate, 16000)
        self.assertEqual(len(pcm), 16000)
        self.assertAlmostEqual(float(np.max(np.abs(pcm / 32768))), .1, places=3)

    def test_retake_preserves_files_and_does_not_inflate_count(self):
        first = self.save()
        replacement = self.save(replaces=first["id"])
        resumed = Session(self.session.folder)
        self.assertEqual(len(resumed.active), 1)
        self.assertEqual(len(resumed.data["clips"]), 2)
        self.assertEqual(replacement["ordinal"], 1)
        self.assertTrue((self.session.folder / first["path"]).exists())
        self.assertFalse(resumed.data["clips"][0]["active"])
        with self.assertRaises(ValueError):
            self.save("Hey Kia", replaces=replacement["id"])
        self.assertEqual(Session(self.session.folder).counts["Hey Tia"], 1)

    def test_complete_each_category_before_advancing_and_resume_existing_takes(self):
        self.assertEqual(self.session.next_phrase(), "Hey Tia")
        self.save()
        self.save("Hey Kia")
        self.save("Hey Chia")
        self.assertEqual(self.session.next_phrase(), "Hey Tia")
        self.assertEqual(Session(self.session.folder).next_phrase(), "Hey Tia")
        self.save()
        self.assertEqual(self.session.next_phrase(), "Hey Kia")
        with self.assertRaises(ValueError):
            self.save()
        self.save("Hey Kia")
        self.assertEqual(self.session.next_phrase(), "Hey Chia")
        self.assertEqual(latest_unfinished(self.parent).folder, self.session.folder)

    def test_no_normalization_and_resampling_length(self):
        out = model_audio(self.audio * .03, 44100)
        self.assertEqual(len(out), 16000)
        self.assertLess(np.max(np.abs(out)), .0031)
        self.assertEqual(quality(np.zeros(16000))["quality_flags"], ["very_quiet_or_silent"])
        self.assertIn("clipping", quality(np.ones(16000))["quality_flags"])
        with self.assertRaises(ValueError):
            model_audio(np.array([np.nan]), 16000)

    def test_path_cannot_escape_session(self):
        with self.assertRaises(ValueError):
            checked_path(self.session.folder, "../../outside.wav")

    def test_session_lock_and_release(self):
        self.session.acquire()
        other = Session(self.session.folder)
        with self.assertRaises(RuntimeError):
            other.acquire()
        self.session.release()
        other.acquire()
        other.release()

    def test_frames_preserve_state_until_next_clip(self):
        class FakeModel:
            model_names = ["fixture"]
            def reset(self):
                self.steps = 0
            def predict(self, audio):
                self.steps += 1
                if len(audio) != 1280:
                    raise AssertionError("Wrong frame length")
                return {"fixture": self.steps / 10}
        model = FakeModel()
        audio = np.zeros(1280 * 3 + 41, dtype=np.int16)
        self.assertEqual(score_clip(model, audio), {"fixture": [.1, .2, .3]})
        self.assertEqual(score_clip(model, audio), {"fixture": [.1, .2, .3]})


if __name__ == "__main__":
    unittest.main()
