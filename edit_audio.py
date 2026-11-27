"""Перегенерировать одно-два слова внутри готовой озвучки: F5-TTS (ESpeech-TTS-1, русский), режим правки.

Пример:
  .venv\\Scripts\\python.exe edit_audio.py --audio фраза.wav ^
      --target "Уберите её с [окн+а], пока за вами не приехал наряд." --takes 6

Слова в [квадратных скобках] переговариваются, '+' — перед ударной гласной.
Остальной текст должен совпадать с тем, что звучит в записи (место слова ищет Whisper).
Модель стирает кусок спектрограммы со словом и дорисовывает его по тексту, глядя на звук вокруг.
На выходе в outputs/<имя>/: takeN.wav — исходная запись, заменён только кусок со словом.
"""
import argparse, difflib, os, random, re, sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from config import CLI_WHISPER_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))
SR, HOP, N_MEL = 24000, 256, 100
MODEL_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"


def load_wav(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(wav.T.copy()), sr


def norm(w):
    return re.sub(r"[^\w]", "", w.lower().replace("ё", "е").replace("+", ""))


def whisper_words(wav, sr, whisper):
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=whisper, dtype=torch.float16, device="cuda:0")
    x = torchaudio.functional.resample(wav.mean(0), sr, 16000).numpy()
    out = asr({"raw": x, "sampling_rate": 16000}, return_timestamps="word",
              generate_kwargs={"language": "russian", "task": "transcribe"})
    del asr
    torch.cuda.empty_cache()
    return [(c["text"].strip(), c["timestamp"][0], c["timestamp"][1]) for c in out["chunks"] if c["text"].strip()]


def parse_target(target):
    words = target.replace("[", " [ ").replace("]", " ] ").split()
    tgt, marked, inside = [], [], False
    for w in words:
        if w == "[":
            inside = True
        elif w == "]":
            inside = False
        elif not re.search(r"\w", w) and tgt:
            tgt[-1] += w  # пунктуация, отбитая скобкой
        else:
            if inside:
                marked.append(len(tgt))
            tgt.append(w)
    return tgt, marked


def accent_text(tgt, marked):
    """Ударения RUAccent на всех словах, где пользователь сам не поставил '+'."""
    from ruaccent import RUAccent
    acc = RUAccent()
    acc.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
    plain = " ".join(w.replace("+", "") for w in tgt)
    auto = acc.process_all(plain).split()
    if len(auto) != len(tgt):  # RUAccent склеил/разбил слова — берём как есть
        print("RUAccent изменил число слов, ударения только из текста пользователя")
        return " ".join(tgt)
    return " ".join(t if ("+" in t or i in marked) else a for i, (t, a) in enumerate(zip(tgt, auto)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--target", required=True, help="текст записи, переговариваемые слова в [скобках]")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "models", "espeech", "espeech_tts_rlv2.pt"))
    ap.add_argument("--vocab", default=os.path.join(HERE, "models", "espeech", "vocab.txt"))
    ap.add_argument("--vocos", default=os.path.join(HERE, "models", "vocos"))
    ap.add_argument("--whisper", default=CLI_WHISPER_MODEL)
    ap.add_argument("--span", default=None, help="вручную: 'начало,конец' в секундах вместо Whisper")
    ap.add_argument("--takes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.03, help="захват по краям слова, с")
    ap.add_argument("--stretch", default="1.0,1.1,0.95", help="длительность нового куска относительно старого, по кругу")
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--no_accent", action="store_true", help="не ставить ударения RUAccent на остальные слова")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tgt, marked = parse_target(args.target)
    if not marked and not args.span:
        sys.exit("Отметь слова для замены [в скобках] или задай --span")
    orig, osr = load_wav(args.audio)
    dur = orig.shape[1] / osr

    if args.span:
        start, end = map(float, args.span.split(","))
    else:
        ww = whisper_words(orig, osr, args.whisper)
        print("Whisper:", " ".join(w for w, _, _ in ww))
        sm = difflib.SequenceMatcher(a=[norm(w) for w in tgt], b=[norm(w) for w, _, _ in ww], autojunk=False)
        a2b = {blk.a + k: blk.b + k for blk in sm.get_matching_blocks() for k in range(blk.size)}
        hit = [a2b[i] for i in marked if i in a2b]
        if not hit:
            sys.exit("Не нашёл отмеченные слова в распознанном тексте — задай --span вручную")
        start, end = ww[min(hit)][1], ww[max(hit)][2]
    start, end = max(start - args.margin, 0.0), min(end + args.margin, dur)
    print(f"заменяю {start:.2f}–{end:.2f} с из {dur:.2f} с")

    text = " ".join(tgt) if args.no_accent else accent_text(tgt, marked)
    print("текст:", text)

    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from f5_tts.model import DiT
    dev = "cuda"
    model = load_model(DiT, MODEL_CFG, args.ckpt, vocab_file=args.vocab, device=dev)
    vocoder = load_vocoder(is_local=True, local_path=args.vocos, device=dev)

    audio = torchaudio.functional.resample(orig.mean(0, keepdim=True), osr, SR)
    rms = audio.square().mean().sqrt()
    gain = 0.1 / rms if rms < 0.1 else 1.0
    audio = (audio * gain).to(dev)
    with torch.inference_mode():
        mel = model.mel_spec(audio).permute(0, 2, 1)  # [1, T, 100]
    s_f, e_f = round(start * SR / HOP), round(end * SR / HOP)

    out_dir = args.out or os.path.join(HERE, "outputs", os.path.splitext(os.path.basename(args.audio))[0])
    os.makedirs(out_dir, exist_ok=True)
    stretches = [float(x) for x in args.stretch.split(",")]
    for t in range(args.takes):
        seed = args.seed + t
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        st = stretches[t % len(stretches)]
        new_f = max(1, round((e_f - s_f) * st))
        cond = torch.cat([mel[:, :s_f], torch.zeros(1, new_f, N_MEL, device=dev), mel[:, e_f:]], dim=1)
        mask = torch.ones(1, cond.shape[1], dtype=torch.bool, device=dev)
        mask[:, s_f:s_f + new_f] = False
        with torch.inference_mode():
            gen, _ = model.sample(cond=cond, text=[text], duration=cond.shape[1], steps=args.nfe,
                                  cfg_strength=args.cfg, sway_sampling_coef=-1.0, seed=seed, edit_mask=mask)
            wav = vocoder.decode(gen.float().permute(0, 2, 1)).cpu() / gain  # [1, N] 24 кГц

        # вклейка нового куска в исходную запись: кроссфейд 15 мс на каждом стыке
        a, b = s_f * HOP, (s_f + new_f) * HOP
        piece = torchaudio.functional.resample(wav[:, a:b], SR, osr).expand(orig.shape[0], -1).clone()
        oa, ob = round(s_f * HOP / SR * osr), round(e_f * HOP / SR * osr)
        fade = int(0.015 * osr)
        ramp = torch.linspace(0, 1, fade)
        head, tail = orig[:, :oa + fade], orig[:, ob - fade:]
        piece[:, :fade] = piece[:, :fade] * ramp + head[:, -fade:] * (1 - ramp)
        piece[:, -fade:] = piece[:, -fade:] * (1 - ramp) + tail[:, :fade] * ramp
        spliced = torch.cat([head[:, :-fade], piece, tail[:, fade:]], dim=1)
        sf.write(os.path.join(out_dir, f"take{t + 1}.wav"), spliced.numpy().T, osr, subtype="PCM_16")
        print(f"дубль {t + 1}: длина ×{st}, кусок {piece.shape[1] / osr:.2f} с")
    print("готово:", out_dir)


if __name__ == "__main__":
    main()
