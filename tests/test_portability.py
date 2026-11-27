import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def read_config(self, cwd, overrides=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("F5_EDIT_")}
        env.update(overrides or {})
        code = (
            "import importlib.util, json; "
            f"s=importlib.util.spec_from_file_location('config', {str(ROOT / 'config.py')!r}); "
            "c=importlib.util.module_from_spec(s); s.loader.exec_module(c); "
            "print(json.dumps({k: str(getattr(c, k)) for k in "
            "['WHISPER_MODEL','CLI_WHISPER_MODEL','ENHANCE_DIR','SEPARATOR_PYTHON','FFMPEG']}))"
        )
        return json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], cwd=cwd, env=env, text=True))

    def test_defaults_are_independent_of_working_directory(self):
        with tempfile.TemporaryDirectory() as cwd:
            cfg = self.read_config(cwd)
        self.assertEqual(cfg["WHISPER_MODEL"], "large-v3")
        self.assertEqual(cfg["CLI_WHISPER_MODEL"], "openai/whisper-large-v3")
        self.assertEqual(Path(cfg["ENHANCE_DIR"]), ROOT / "voice_enhance")
        self.assertTrue(Path(cfg["SEPARATOR_PYTHON"]).is_relative_to(ROOT / ".venv_sep"))

    def test_user_paths_with_spaces_are_preserved(self):
        with tempfile.TemporaryDirectory(prefix="f5 edit ") as cwd:
            overrides = {
                "F5_EDIT_WHISPER_MODEL": str(Path(cwd) / "whisper ct2"),
                "F5_EDIT_CLI_WHISPER_MODEL": "openai/whisper-small",
                "F5_EDIT_FFMPEG": str(Path(cwd) / "ffmpeg custom"),
                "F5_EDIT_ENHANCE_DIR": str(Path(cwd) / "enhancement modules"),
                "F5_EDIT_SEPARATOR_PYTHON": str(Path(cwd) / "separator python"),
            }
            # Resolve while the temporary directory exists: Windows CI may use an 8.3 alias.
            expected_enhance = Path(overrides["F5_EDIT_ENHANCE_DIR"]).resolve()
            cfg = self.read_config(cwd, overrides)
        for setting, env_name in [("WHISPER_MODEL", "F5_EDIT_WHISPER_MODEL"),
                                  ("CLI_WHISPER_MODEL", "F5_EDIT_CLI_WHISPER_MODEL"),
                                  ("FFMPEG", "F5_EDIT_FFMPEG"),
                                  ("ENHANCE_DIR", "F5_EDIT_ENHANCE_DIR"),
                                  ("SEPARATOR_PYTHON", "F5_EDIT_SEPARATOR_PYTHON")]:
            if setting == "ENHANCE_DIR":
                self.assertEqual(Path(cfg[setting]), expected_enhance)
            else:
                self.assertEqual(cfg[setting], overrides[env_name])


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.hub = types.ModuleType("huggingface_hub")
        self.hub.hf_hub_download = Mock()
        spec = importlib.util.spec_from_file_location("download_models", ROOT / "download_models.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}):
            spec.loader.exec_module(self.module)

    def test_import_does_not_download(self):
        self.hub.hf_hub_download.assert_not_called()

    def test_transient_error_retries_to_repository_directory(self):
        self.hub.hf_hub_download.side_effect = [OSError("interrupted"), "downloaded"]
        with patch.object(self.module.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            self.module.download([("repo/model", "weights.pt", "models/example")], attempts=2)
        self.assertEqual(self.hub.hf_hub_download.call_count, 2)
        self.hub.hf_hub_download.assert_called_with(
            "repo/model", "weights.pt", local_dir=str(ROOT / "models/example"))

    def test_permanent_failure_is_reported_and_stops_later_downloads(self):
        self.hub.hf_hub_download.side_effect = OSError("unavailable")
        with patch.object(self.module.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(OSError, "unavailable"):
                self.module.download([("repo/model", "a.pt", "models/a"),
                                      ("repo/model", "b.pt", "models/b")], attempts=2)
        self.assertEqual(self.hub.hf_hub_download.call_count, 2)


if __name__ == "__main__":
    unittest.main()
