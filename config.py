"""Portable defaults. Override with environment variables before starting Python."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WHISPER_MODEL = os.environ.get("F5_EDIT_WHISPER_MODEL", "large-v3")
CLI_WHISPER_MODEL = os.environ.get("F5_EDIT_CLI_WHISPER_MODEL", "openai/whisper-large-v3")
FFMPEG = os.environ.get("F5_EDIT_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
ENHANCE_DIR = Path(os.environ.get("F5_EDIT_ENHANCE_DIR", str(ROOT / "voice_enhance"))).expanduser().resolve()
_separator_python = ROOT / ".venv_sep" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SEPARATOR_PYTHON = os.environ.get("F5_EDIT_SEPARATOR_PYTHON", str(_separator_python))
