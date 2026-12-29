import json
import tempfile
import unittest
from pathlib import Path

from run import MODES, TOPICS, prepare, summarize


class StudyTest(unittest.TestCase):
    def test_matrix(self):
        for topic in TOPICS:
            for count, mode in enumerate(MODES):
                with tempfile.TemporaryDirectory() as tmp:
                    cmd, files = prepare(Path(tmp), f"{topic}/{mode}", "sample", 1)
                    self.assertEqual(len(files), count)
                    self.assertIn("--tools" if count else "--no-tools", cmd)
                    provider = json.loads(Path(tmp, "models.json").read_text())[
                        "providers"
                    ]["pico"]
                    self.assertEqual(
                        provider["headers"],
                        {"X-Tenant-Id": "sample", "X-Priority": "1"},
                    )

    def test_missing_read(self):
        events = [
            {
                "type": "message_end",
                "message": {"role": "assistant", "stopReason": "stop"},
            }
        ]
        self.assertFalse(summarize(events, ["note.md"])["ok"])
        self.assertTrue(summarize(events, [])["ok"])

    def test_private_sample_only_contains_final_text(self):
        def event(stop, text):
            return {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": stop,
                    "content": [
                        {"type": "thinking", "thinking": "hidden"},
                        {"type": "text", "text": text},
                    ],
                },
            }

        events = [event("toolUse", "intermediate"), event("stop", "final")]
        self.assertNotIn("answer", summarize(events, []))
        self.assertEqual(summarize(events, [], True)["answer"], "final")
        events.append(event("error", "partial"))
        self.assertIsNone(summarize(events, [], True)["answer"])
