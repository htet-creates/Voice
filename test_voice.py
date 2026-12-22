"""Run with python -m unittest after installing requirements-local.txt."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch


class VoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False"}),
            patch("local_gpu.select_gpu", return_value=("cpu", torch.float32)),
            patch("huggingface_hub.snapshot_download"),
            patch("qwen_tts.Qwen3TTSModel.from_pretrained"),
        ):
            import gpu_app
            cls.app = gpu_app

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "test.wav")
        sf.write(self.path, np.zeros((48000, 2)), 24000)
        self.app.model.reset_mock()
        self.app.model.generate_voice_clone.return_value = ([np.ones(2400) * 0.1], 24000)

    def test_repeat_and_split(self):
        for _ in range(2):
            wav = Path(self.app.speak("မင်္ဂလာပါ\nHello", self.path))
            self.addCleanup(wav.unlink, missing_ok=True)
            self.assertEqual(sf.info(wav).frames, 8800)
        self.assertEqual(self.app.model.create_voice_clone_prompt.call_count, 2)
        calls = self.app.model.generate_voice_clone.call_args_list
        self.assertEqual([c.kwargs["text"] for c in calls], [["မင်္ဂလာပါ"], ["Hello"]] * 2)

    def test_bad_input(self):
        for text in (" ", "x"*141, "x\n"*17, ("x"*140+"\n")*8):
            with self.assertRaises(self.app.gr.Error):
                self.app.speak(text, self.path)
        sf.write(self.path, np.zeros(12000), 24000)
        with self.assertRaises(self.app.gr.Error):
            self.app.speak("Hello", self.path)
        self.app.model.generate_voice_clone.assert_not_called()

    def test_invalid_output(self):
        self.app.model.generate_voice_clone.return_value = ([np.array([np.nan])], 24000)
        with self.assertRaises(self.app.gr.Error):
            self.app.speak("Hello", self.path)
