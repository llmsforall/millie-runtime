"""Exercise launcher dispatch without loading large model files."""
from contextlib import ExitStack
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chat


class LaunchRequested(Exception):
    pass


class FlashLauncherTest(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        scratch = contexts.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(scratch).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        self.runtime = self.root / "runtime"
        self.assets = self.runtime / "share/millie2/flash"
        self.assets.mkdir(parents=True)
        self.server = self.runtime / "bin/millie-serve-flash"
        self.server.parent.mkdir()
        self.server.touch()
        (self.assets / "metal-profile.json").touch()
        self.projector = self.assets / "Millie-2-Flash-preview-vision-Q4_0.gguf"
        self.projector.touch()
        self.entry = "Millie-Qwen4-35B-A3B-Q4-00001-of-00008.gguf"
        contexts.enter_context(patch.object(chat, "cache_root", return_value=self.root / "cache"))
        contexts.enter_context(patch.dict(os.environ, clear=True))
        contexts.enter_context(patch("sys.argv", ["millie-chat", str(self.model), "--runtime-dir", str(self.runtime)]))

    def artifact(self, directory, name):
        path = directory / name
        path.write_text(name, encoding="utf-8")
        return {"name": name, "bytes": path.stat().st_size, "sha256": chat.file_digest(path)}

    def qwen4(self):
        source = Path(chat.__file__).resolve().parent / "flash/qwen4-release.json"
        release = json.loads(source.read_text(encoding="utf-8"))
        release["files"] = [self.artifact(self.model, item["name"]) for item in release["files"]]
        release["bundled_draft"] = self.artifact(self.assets, release["bundled_draft"]["name"])
        (self.assets / "qwen4-release.json").write_text(json.dumps(release), encoding="utf-8")

    def launch(self, system, exec_call):
        with patch("platform.system", return_value=system), patch(exec_call, side_effect=LaunchRequested) as run:
            with self.assertRaises(LaunchRequested):
                chat.main()
        return run.call_args.args

    def test_qwen4_uses_published_entry_and_assets_on_macos(self):
        self.qwen4()
        server, command = self.launch("Darwin", "os.execv")
        self.assertEqual(server, self.server)
        self.assertEqual(command[1], str(self.model / self.entry))
        self.assertEqual(command[-2:], ["--mmproj", str(self.projector)])
        self.assertEqual(os.environ["DF_MODEL"], str(self.assets / "radix-q8.gguf"))

    def test_replaced_shard_invalidates_verification(self):
        self.qwen4()
        self.launch("Linux", "os.execve")
        path = self.model / self.entry
        path.write_bytes(b"!" * path.stat().st_size)
        with patch("platform.system", return_value="Linux"), patch("sys.stderr", new_callable=StringIO) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                chat.main()
        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("does not match the pinned", errors.getvalue())

    def test_rejects_mixed_model_directories(self):
        self.qwen4()
        self.artifact(self.model, "Millie-2-Flash-preview-00001-of-00008.gguf")
        with patch("platform.system", return_value="Darwin"), patch("sys.stderr", new_callable=StringIO) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                chat.main()
        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("only one Flash-family model", errors.getvalue())

    def test_legacy_preview_still_uses_original_entry(self):
        prefix = "Millie-2-Flash-preview"
        for index in range(1, 9):
            self.artifact(self.model, f"{prefix}-{index:05d}-of-00008.gguf")
        self.artifact(self.model, "flash-router.bin")
        _, command = self.launch("Darwin", "os.execv")
        self.assertEqual(command[1], str(self.model / f"{prefix}-00001-of-00008.gguf"))
        self.assertIsNone(os.environ.get("DF_MODEL"))


if __name__ == "__main__":
    unittest.main()
