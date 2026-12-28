"""CPU checks for the two retakes and the two real-time policies. No device I/O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from duo_lab.imitation import local
from duo_lab.imitation.perform import perform
from fy.ear import SR
from fy.portable import EXAMPLE


class Preview4(unittest.TestCase):
    def test_sheet_only_and_guided_are_separate(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            weights = local.model_ids()
            folder = local.practice(EXAMPLE.with_name("phrase.wav"), base)
            original = json.loads((folder / "report.json").read_bytes())
            self.assertGreater(original["played"], 0)
            # The writer reads back each new WAV for validation. Allow that
            # but reject reads of the input and of the initial comparison.
            read = sf.read

            def read_output(path, *args, **kwargs):
                self.assertEqual(Path(path).parent.parent, base)
                self.assertTrue(Path(path).parent.name.startswith("retake-"))
                return read(path, *args, **kwargs)

            with patch.object(sf, "read", side_effect=read_output), \
                 patch.object(local, "study", side_effect=AssertionError("fit again")):
                independent = local.repeat(folder / "sheet.json", base)
                guided = local.repeat(folder / "practice.npz", base)
            replay = json.loads((independent / "report.json").read_bytes())
            self.assertFalse(replay["reference_used"])
            self.assertEqual(original["independent"], replay["independent"])
            self.assertFalse((independent / "04-guided.wav").exists())
            self.assertFalse((guided / "03-independent.wav").exists())
            self.assertEqual(weights, local.model_ids())
            for out, name in [(independent, "03-independent.wav"), (guided, "04-guided.wav")]:
                a, sr = sf.read(folder / name, dtype="int16")
                b, _ = sf.read(out / name, dtype="int16")
                self.assertEqual(sr, SR)
                self.assertGreater(np.max(np.abs(a)), 0)
                np.testing.assert_array_equal(a[:, 0], a[:, 1])
                np.testing.assert_array_equal(a, b)

    def test_stop_or_continue_after_silence(self):
        x, sr = sf.read(EXAMPLE, dtype="float32", frames=10 * SR)
        self.assertEqual(sr, SR)
        padded = np.pad(x, (0, 8 * SR))
        stopped, first = perform(padded, SR, relay=False)
        solo, second = perform(padded, SR, relay=True)
        self.assertTrue(first["notes"])
        self.assertTrue(second["handoffs"])
        self.assertFalse(stopped[-SR:].any())
        self.assertGreater(np.max(np.abs(solo[-3 * SR:])), 0.0001)
        self.assertTrue(any(n["at"] > 14 for n in second["notes"]))


if __name__ == "__main__":
    unittest.main()
