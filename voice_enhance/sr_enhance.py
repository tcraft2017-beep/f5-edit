"""Расширение полосы до 48 кГц моделью ClearerVoice MossFormer2_SR_48K: дорисовывает срезанные верха,
голос, комната и реверберация остаются из оригинала (в отличие от Sidon, который пересинтезирует сухой голос).

Пример:
  python sr_enhance.py запись.mp3 [ещё.wav | папка ...] [--out папка]
Результат: <имя>_sr.wav рядом с исходником (для видео ещё <имя>_sr.mp4).
Модель задирает 4–11 кГц с горбом около 9–10 кГц, поэтому по умолчанию срезаем колокол 9.5 кГц −4.5 дБ (--eq).
"""
import argparse, os, sys, tempfile, time

import numpy as np
import soundfile as sf
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sidon_enhance import AUDIO_EXT, VIDEO_EXT, match_level, read_audio, mux_video  # noqa: E402

OUT_SR = 48000


class MossSR:
    def __init__(self):
        from clearvoice import ClearVoice
        cwd = os.getcwd()
        os.chdir(os.path.join(HERE, "models"))  # ClearVoice ищет веса в ./checkpoints/<модель>
        try:
            self.cv = ClearVoice(task="speech_super_resolution", model_names=["MossFormer2_SR_48K"])
        finally:
            os.chdir(cwd)
        self._fix_vocoder()

    def _fix_vocoder(self):
        """Чекпойнт вокодера хранит weight_norm парами weight_g/weight_v, а модель ждёт готовый weight —
        ClearVoice молча пропускает такие ключи, и 78 слоёв остаются случайными. Собираем weight = g·v/‖v‖."""
        gen = self.cv.models[0].model[1]
        ck = torch.load(os.path.join(HERE, "models", "checkpoints", "MossFormer2_SR_48K", "last_best_checkpoint_g.pt"),
                        map_location="cpu")
        ck = ck.get("generator", ck)
        state = gen.state_dict()
        fixed = {}
        for k in state:
            if k in ck:
                fixed[k] = ck[k]
            elif k.endswith(".weight") and k[:-6] + "weight_g" in ck:
                g, v = ck[k[:-6] + "weight_g"], ck[k[:-6] + "weight_v"]
                fixed[k] = g * v / v.flatten(1).norm(dim=1).view(-1, *[1] * (v.dim() - 1))
        missing = [k for k in state if k not in fixed]
        if missing:
            raise RuntimeError(f"вокодер: нет весов для {missing[:5]}")
        gen.load_state_dict(fixed)

    def __call__(self, wav, sr):
        """wav: [N] моно → [M] моно 48 кГц."""
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.wav")
            sf.write(src, wav, sr, subtype="FLOAT")
            out = self.cv(input_path=src, online_write=False)
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        return out[:int(OUT_SR / sr * len(wav))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--eq", default="9500:-4.5:1.0",
                    help="колокол 'частота:дБ:Q' против резонанса модели около 10 кГц; 'off' — без эквалайзера")
    args = ap.parse_args()
    eq = None if args.eq.lower() in ("off", "0", "") else [float(x) for x in args.eq.split(":")]
    t = time.time()
    model = MossSR()
    print(f"модель загружена за {time.time() - t:.1f} с", flush=True)
    files = []
    for f in args.files:
        if os.path.isdir(f):
            files += sorted(os.path.join(f, n) for n in os.listdir(f)
                            if os.path.splitext(n)[1].lower() in AUDIO_EXT | VIDEO_EXT and "_sr" not in n
                            and "_sidon" not in n)
        else:
            files.append(f)
    for path in files:
        wav, sr = read_audio(path)
        t = time.time()
        with torch.inference_mode():
            out = model(wav, sr)
            if eq:
                out = torchaudio.functional.equalizer_biquad(torch.from_numpy(out), OUT_SR, *eq).numpy()
            out = match_level(out, wav)
        dt = time.time() - t
        stem, ext = os.path.splitext(os.path.basename(path))
        out_dir = args.out or os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, stem + "_sr.wav")
        sf.write(dst, out, OUT_SR, subtype="PCM_24")
        if ext.lower() in VIDEO_EXT:
            dst = mux_video(path, dst)
        print(f"{dst}  ({len(wav) / sr:.1f} с звука за {dt:.1f} с)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
