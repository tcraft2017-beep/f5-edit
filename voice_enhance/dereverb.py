"""Выделить реверберацию из записи (Mel-Band Roformer De-Reverb Mono, anvuew). Запуск только из .venv_sep:
  .venv_sep\\Scripts\\python.exe dereverb.py вход.wav реверберация.wav
На выходе — моно-дорожка только с реверберацией, та же частота и длина, что у входа.
Её накладывают на сухой голос Sidon, чтобы вернуть комнату (см. README_RU.md).
"""
import os, sys, tempfile

import numpy as np
import soundfile as sf
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "dereverb_mel_band_roformer_mono_anvuew.ckpt"  # обычная модель anvuew на моно почти ничего не выделяет


def main(src, dst):
    from audio_separator.separator import Separator
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    n = x.shape[0]
    with tempfile.TemporaryDirectory() as td:
        sep = Separator(model_file_dir=os.path.join(HERE, "models", "separator"), output_dir=td,
                        output_format="WAV", sample_rate=sr)
        sep.load_model(model_filename=MODEL)
        for f in sep.separate(src):
            name = os.path.basename(f).lower()
            if "(reverb)" in name:
                y, ysr = sf.read(f if os.path.isabs(f) else os.path.join(td, f), dtype="float32", always_2d=True)
                break
        else:
            sys.exit("модель не вернула дорожку (reverb)")
    y = y.mean(1)
    if ysr != sr:
        y = torchaudio.functional.resample(torch.from_numpy(y), ysr, sr).numpy()
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    sf.write(dst, y, sr, subtype="FLOAT")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
