"""Восстановление качества голоса моделью Sidon (sarulab-speech/sidon-v0.1): на выходе 48 кГц.

Пример:
  python sidon_enhance.py запись.mp3 [ещё.wav | папка ...] [--out папка]
По умолчанию результат кладётся рядом: <имя>_sidon.wav. Видео тоже можно: звук заменяется, картинка копируется.
Первый файл обрабатывается ~10 с (прогрев видеокарты), следующие — доли секунды, поэтому лучше давать пачкой.
"""
import argparse, os, shutil, subprocess, sys, tempfile, time

import numpy as np
import soundfile as sf
import torch
import torchaudio
import transformers

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
FFMPEG = os.environ.get("F5_EDIT_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
OUT_SR = 48000
CHUNK_S = 96  # как в демо авторов: длинные записи режутся на куски с переносом одного кадра признаков


class Sidon:
    def __init__(self, device="cuda"):
        self.dev = device
        self.fe = torch.jit.load(os.path.join(MODELS, "sidon", "feature_extractor_cuda.pt"), map_location=device)
        self.decoder = torch.jit.load(os.path.join(MODELS, "sidon", "decoder_cuda.pt"), map_location=device)
        self.prep = transformers.SeamlessM4TFeatureExtractor.from_pretrained(os.path.join(MODELS, "w2v-bert-2.0"))

    @torch.inference_mode()
    def __call__(self, wav, sr):
        """wav: [N] float32 моно → [M] float32 моно 48 кГц той же длительности."""
        n_out = int(OUT_SR / sr * wav.shape[0])
        x = torch.from_numpy(wav).float().view(1, -1)
        x = 0.9 * x / x.abs().max().clamp_min(1e-6)
        x = torchaudio.functional.highpass_biquad(x, sr, 50)
        x16 = torchaudio.functional.resample(x, sr, 16000)
        x16 = torch.nn.functional.pad(x16, (0, 24000))
        outs, cache = [], None
        for chunk in x16.view(-1).split(16000 * CHUNK_S):
            inp = self.prep(torch.nn.functional.pad(chunk, (160, 160)).numpy(), sampling_rate=16000,
                            return_tensors="pt")
            feat = self.fe(inp["input_features"].to(self.dev))["last_hidden_state"]
            if cache is not None:
                feat = torch.cat([cache, feat], dim=1)
            outs.append(self.decoder(feat.transpose(1, 2)).view(-1)[:-960])
            cache = feat[:, -1:]
        return torch.cat(outs).float().cpu().numpy()[:n_out]


def read_audio(path):
    """Любой файл (mp3, видео) → моно float32 и частота, через ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "a.wav")
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-vn", "-ac", "1",
                        "-c:a", "pcm_f32le", tmp], check=True)
        wav, sr = sf.read(tmp, dtype="float32")
    return wav, sr


def match_level(out, ref):
    """Громкость как у исходника (по RMS), но без перегруза."""
    g = np.sqrt(np.mean(ref ** 2)) / max(np.sqrt(np.mean(out ** 2)), 1e-9)
    out = out * g
    peak = np.abs(out).max()
    return out * (0.98 / peak) if peak > 0.98 else out


def mux_video(video, wav_path):
    """Видео с новым звуком: картинка копируется без перекодирования. Возвращает путь к mp4."""
    mp4 = os.path.splitext(wav_path)[0] + ".mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", video, "-i", wav_path,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", mp4],
                   check=True)
    return mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None, help="папка для результатов (по умолчанию рядом с исходником)")
    args = ap.parse_args()

    t = time.time()
    model = Sidon()
    print(f"модель загружена за {time.time() - t:.1f} с", flush=True)
    files = []
    for f in args.files:  # папки разворачиваем в список аудио/видео, уже улучшенные пропускаем
        if os.path.isdir(f):
            files += sorted(os.path.join(f, n) for n in os.listdir(f)
                            if os.path.splitext(n)[1].lower() in AUDIO_EXT | VIDEO_EXT and "_sidon" not in n)
        else:
            files.append(f)
    for path in files:
        wav, sr = read_audio(path)
        t = time.time()
        out = match_level(model(wav, sr), wav)
        dt = time.time() - t
        stem, ext = os.path.splitext(os.path.basename(path))
        out_dir = args.out or os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, stem + "_sidon.wav")
        sf.write(dst, out, OUT_SR, subtype="PCM_24")
        if ext.lower() in VIDEO_EXT:
            dst = mux_video(path, dst)
        print(f"{dst}  ({len(wav) / sr:.1f} с звука за {dt:.1f} с)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
