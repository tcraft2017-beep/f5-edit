"""Веб-редактор озвучки: загрузить видео/аудио → Whisper → поправить слова → F5-TTS перегенерирует их → собрать;
затем (или сразу) улучшить качество: Sidon + комната из оригинала (De-Reverb), варианты с разной долей реверберации.

Запуск: start.bat (или .venv\\Scripts\\python.exe app.py), страница http://127.0.0.1:8790
Каждый кусок генерируется отдельно, с окном контекста вокруг (модель видит до CONTEXT_S секунд звука с
каждой стороны), поэтому длина ролика не ограничена.
"""
import gc, json, os, re, shutil, subprocess, sys, threading, time, traceback, uuid

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from config import ENHANCE_DIR, FFMPEG, SEPARATOR_PYTHON, WHISPER_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from edit_audio import HOP, MODEL_CFG, N_MEL, SR, load_wav  # noqa: E402

WORK = os.path.join(HERE, "work")
# faster-whisper (CTranslate2): имя модели или путь из переменной окружения.
WHISPER = WHISPER_MODEL
LOW_VRAM_MB = 2500  # меньше свободной видеопамяти — предупреждаем, что генерация может ползти
CONTEXT_S = 8.0  # сколько звука вокруг куска видит модель
FADE_S = 0.015
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

app = FastAPI()
gpu = threading.Lock()
_models = {}
jobs = {}  # id задачи -> {state: run|done|error, progress 0..1 или None, message, result, error, t0}


# ---------------------------------------------------------------- модели (грузятся при первом обращении)

def whisper():
    if "asr" not in _models:
        from faster_whisper import WhisperModel  # после torch: cuBLAS/cuDNN берутся из torch\lib
        _models["asr"] = WhisperModel(WHISPER, device="cuda", compute_type="float16")
    return _models["asr"]


def drop_whisper():
    """Whisper занимает ~3 ГБ видеопамяти; перед F5 выгружаем, чтобы не вылезти в общую память Windows."""
    if _models.pop("asr", None) is not None:
        gc.collect()
        torch.cuda.empty_cache()


def f5():
    if "f5" not in _models:
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        m = os.path.join(HERE, "models")
        _models["f5"] = load_model(DiT, MODEL_CFG, os.path.join(m, "espeech", "espeech_tts_rlv2.pt"),
                                   vocab_file=os.path.join(m, "espeech", "vocab.txt"), device="cuda")
        _models["vocoder"] = load_vocoder(is_local=True, local_path=os.path.join(m, "vocos"), device="cuda")
    return _models["f5"], _models["vocoder"]


def accentizer():
    if "acc" not in _models:
        from ruaccent import RUAccent
        acc = RUAccent()
        acc.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
        _models["acc"] = acc
    return _models["acc"]


def accent(words):
    """Ударения RUAccent там, где пользователь сам не поставил '+'."""
    auto = accentizer().process_all(" ".join(w.replace("+", "") for w in words)).split()
    if len(auto) != len(words):
        return " ".join(words)
    return " ".join(w if "+" in w else a for w, a in zip(words, auto))


# ---------------------------------------------------------------- проект на диске

def pdir(pid):
    if not re.fullmatch(r"[0-9a-f]{12}", pid):
        raise HTTPException(400, "bad id")
    d = os.path.join(WORK, pid)
    if not os.path.isdir(d):
        raise HTTPException(404, "проект не найден")
    return d


def load_meta(pid):
    with open(os.path.join(pdir(pid), "meta.json"), encoding="utf8") as f:
        return json.load(f)


def save_meta(pid, meta):
    with open(os.path.join(pdir(pid), "meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def run_ffmpeg(*args):
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True,
                       encoding="utf8", errors="replace")
    if r.returncode:
        raise HTTPException(500, "ffmpeg: " + r.stderr[-500:])


def splice(orig, osr, parts):
    """parts: [(oa, ob, piece)] в сэмплах исходника, по порядку; кроссфейд FADE_S на каждом стыке."""
    fade = int(FADE_S * osr)
    ramp = torch.linspace(0, 1, fade)
    out, cur = [], 0
    for oa, ob, piece in parts:
        piece = piece.clone()
        n = min(fade, piece.shape[1] // 2)
        piece[:, :n] = piece[:, :n] * ramp[:n] + orig[:, oa:oa + n] * (1 - ramp[:n])
        piece[:, -n:] = piece[:, -n:] * (1 - ramp[:n]) + orig[:, ob - n:ob] * ramp[:n]
        out += [orig[:, cur:oa], piece]
        cur = ob
    out.append(orig[:, cur:])
    return torch.cat(out, dim=1)


# ---------------------------------------------------------------- фоновые задачи

def start_job(fn, *args):
    jid = uuid.uuid4().hex[:12]
    job = jobs[jid] = {"state": "run", "progress": None, "message": "в очереди…", "result": None, "error": None,
                       "t0": time.time()}

    def run():
        try:
            job["result"] = fn(job, *args)
            job["state"] = "done"
        except HTTPException as e:
            job["error"], job["state"] = str(e.detail), "error"
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job["error"], job["state"] = f"{type(e).__name__}: {e}", "error"
    threading.Thread(target=run, daemon=True).start()
    return {"job": jid}


def take_gpu(job, what):
    """Ждём очередь на видеокарту и проверяем, не заняли ли её другие программы."""
    job["message"] = "жду видеокарту (идёт другая задача редактора)…"
    gpu.acquire()
    free, total = torch.cuda.mem_get_info()
    try:  # сейчас редактор сам ничего не считает, значит загрузку дают чужие программы
        load = int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout.split()[0])
    except Exception:  # noqa: BLE001
        load = 0
    busy = []
    if free / 2**20 < LOW_VRAM_MB:
        busy.append(f"свободно видеопамяти {free / 2**20:.0f} МБ из {total / 2**20:.0f}")
    if load >= 50:
        busy.append(f"видеокарта загружена на {load}%")
    if busy:
        job["warn"] = (f"Видеокарту заняли другие программы (озвучка, субтитры и т.п.): {', '.join(busy)}. "
                       f"Из-за этого {what} может идти в десятки раз медленнее.")


@app.get("/api/job/{jid}")
def job_status(jid: str):
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "нет такой задачи")
    return {k: v for k, v in job.items() if k != "t0"} | {"elapsed": time.time() - job["t0"]}


# ---------------------------------------------------------------- API

@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    pid = uuid.uuid4().hex[:12]
    d = os.path.join(WORK, pid)
    os.makedirs(d)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".bin"
    src = os.path.join(d, "source" + ext)
    with open(src, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return start_job(transcribe, pid, file.filename, src, ext)


def transcribe(job, pid, name, src, ext):
    d = os.path.join(WORK, pid)
    job["message"] = "извлекаю звук…"
    run_ffmpeg("-i", src, "-vn", "-c:a", "pcm_s16le", os.path.join(d, "audio.wav"))
    wav, sr = load_wav(os.path.join(d, "audio.wav"))
    dur = wav.shape[1] / sr
    x = torchaudio.functional.resample(wav.mean(0), sr, 16000).numpy()
    take_gpu(job, "распознавание")
    try:
        if "asr" not in _models:
            job["message"] = "загружаю Whisper…"
        model = whisper()
        job["message"], job["progress"] = f"распознаю речь ({dur:.0f} с)…", 0.0
        segments, _ = model.transcribe(x, language="ru", word_timestamps=True, beam_size=5, vad_filter=True,
                                       condition_on_previous_text=False)
        words = []
        for seg in segments:  # генератор: распознаёт по ходу перебора
            job["progress"] = min(0.99, seg.end / max(dur, 1e-3))
            for w in seg.words or []:
                t = w.word.strip()
                if t:
                    words.append({"w": t, "s": float(w.start), "e": float(min(w.end, dur))})
    finally:
        gpu.release()
    meta = {"name": name, "src": os.path.basename(src), "video": ext in VIDEO_EXT, "sr": sr,
            "dur": dur, "words": words, "gens": {}}
    with open(os.path.join(d, "meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return {"id": pid, **meta}


class Region(BaseModel):
    key: str          # идентификатор куска на странице
    i0: int           # первый и последний заменяемые слова (индексы Whisper)
    i1: int
    start: float      # границы стираемого звука, с
    end: float
    text: str         # новый текст куска (может быть другим числом слов)


class GenReq(BaseModel):
    id: str
    texts: list[str]  # как читать каждое слово контекста (Whisper + подсказки чтения), по индексам Whisper
    regions: list[Region]
    takes: int = 6
    stretch: str = "1.0"
    nfe: int = 32


@app.post("/api/generate")
def generate(req: GenReq):
    if len(req.texts) != len(load_meta(req.id)["words"]):
        raise HTTPException(400, "texts не совпадает со словами")
    return start_job(generate_job, req)


def generate_job(job, req):
    meta = load_meta(req.id)
    d = pdir(req.id)
    words = meta["words"]
    orig, osr = load_wav(os.path.join(d, "audio.wav"))
    stretches = [float(x) for x in req.stretch.replace(" ", "").split(",") if x] or [1.0]
    result = {}
    take_gpu(job, "генерация")
    try:
        drop_whisper()
        if "f5" not in _models:
            job["message"] = "загружаю F5-TTS…"
        model, vocoder = f5()
        # решатель euler: один вызов трансформера на шаг, по ним и считаем проценты
        total, done = len(req.regions) * req.takes * req.nfe, [0]

        def tick(*_):
            done[0] += 1
            job["progress"] = min(0.99, done[0] / total)
        hook = model.transformer.register_forward_pre_hook(tick)
        job["progress"] = 0.0
        for ri, rg in enumerate(req.regions):
            start, end = max(0.0, rg.start), min(meta["dur"], rg.end)
            if end - start < 0.05:
                raise HTTPException(400, f"слишком короткий кусок {rg.key}")
            # окно контекста: целые слова до CONTEXT_S секунд с каждой стороны
            a = rg.i0
            while a > 0 and start - words[a - 1]["s"] <= CONTEXT_S:
                a -= 1
            b = rg.i1
            while b < len(words) - 1 and words[b + 1]["e"] - end <= CONTEXT_S:
                b += 1
            w0 = words[a - 1]["e"] if a > 0 else 0.0
            w0 = min(max(w0, words[a]["s"] - 0.3), start)
            w1 = words[b + 1]["s"] if b < len(words) - 1 else meta["dur"]
            w1 = max(min(w1, words[b]["e"] + 0.3), end)
            ctx = req.texts[a:rg.i0] + [rg.text] + req.texts[rg.i1 + 1:b + 1]
            text_words = [w for t in ctx for w in t.split()]
            text = accent(text_words)

            seg = orig[:, round(w0 * osr):round(w1 * osr)]
            audio = torchaudio.functional.resample(seg.mean(0, keepdim=True), osr, SR)
            rms = audio.square().mean().sqrt()
            gain = float(0.1 / rms) if rms < 0.1 else 1.0
            with torch.inference_mode():
                mel = model.mel_spec((audio * gain).cuda()).permute(0, 2, 1)
            s_f, e_f = round((start - w0) * SR / HOP), round((end - w0) * SR / HOP)
            oa, ob = round(start * osr), round(end * osr)
            takes = []
            for t in range(req.takes):
                job["message"] = f"кусок {ri + 1} из {len(req.regions)} «{rg.text}», дубль {t + 1} из {req.takes}"
                seed = int(time.time() * 1000) % 100000 + t
                st = stretches[t % len(stretches)]
                new_f = max(1, round((e_f - s_f) * st))
                cond = torch.cat([mel[:, :s_f], torch.zeros(1, new_f, N_MEL, device="cuda"), mel[:, e_f:]], dim=1)
                mask = torch.ones(1, cond.shape[1], dtype=torch.bool, device="cuda")
                mask[:, s_f:s_f + new_f] = False
                with torch.inference_mode():
                    gen, _ = model.sample(cond=cond, text=[text], duration=cond.shape[1], steps=req.nfe,
                                          cfg_strength=2.0, sway_sampling_coef=-1.0, seed=seed, edit_mask=mask)
                    wav = vocoder.decode(gen.float().permute(0, 2, 1)).cpu() / gain
                piece = wav[:, s_f * HOP:(s_f + new_f) * HOP]
                piece = torchaudio.functional.resample(piece, SR, osr).expand(orig.shape[0], -1).contiguous()
                name = f"{rg.key}_t{t + 1}_{seed}"
                torch.save(piece, os.path.join(d, name + ".pt"))
                # прослушка: ±1.5 с исходника вокруг нового куска
                ca, cb = max(0, oa - int(1.5 * osr)), min(orig.shape[1], ob + int(1.5 * osr))
                prev = splice(orig[:, ca:cb], osr, [(oa - ca, ob - ca, piece)])
                sf.write(os.path.join(d, name + ".wav"), prev.numpy().T, osr, subtype="PCM_16")
                takes.append({"name": name, "stretch": st, "len": piece.shape[1] / osr,
                              "url": f"/work/{req.id}/{name}.wav"})
            meta["gens"][rg.key] = {"oa": oa, "ob": ob, "text": text, "takes": takes}
            result[rg.key] = {"text": text, "takes": takes, "orig_len": end - start}
    finally:
        if "hook" in locals():
            hook.remove()
        gpu.release()
    save_meta(req.id, meta)
    return result


class RenderReq(BaseModel):
    id: str
    choices: dict[str, str]  # key куска → name дубля


@app.post("/api/render")
def render(req: RenderReq):
    meta = load_meta(req.id)
    d = pdir(req.id)
    orig, osr = load_wav(os.path.join(d, "audio.wav"))
    parts = []
    for key, name in req.choices.items():
        g = meta["gens"].get(key)
        if not g or not re.fullmatch(r"[\w\-]+", name) or name not in [t["name"] for t in g["takes"]]:
            raise HTTPException(400, f"нет дубля {name} для {key}")
        parts.append((g["oa"], g["ob"], torch.load(os.path.join(d, name + ".pt"))))
    parts.sort(key=lambda p: p[0])
    for (a1, b1, _), (a2, _, _) in zip(parts, parts[1:]):
        if a2 < b1:
            raise HTTPException(400, "куски пересекаются")
    out = splice(orig, osr, parts)
    stem = re.sub(r"[^\w\- ]", "_", os.path.splitext(meta["name"])[0])
    stamp = time.strftime("%H%M%S")
    wav_path = os.path.join(d, f"{stem}_edit_{stamp}.wav")
    sf.write(wav_path, out.numpy().T, osr, subtype="PCM_16")
    res = {"audio": f"/work/{req.id}/{os.path.basename(wav_path)}",
           "shift": (out.shape[1] - orig.shape[1]) / osr}
    if meta["video"]:
        mp4 = os.path.join(d, f"{stem}_edit_{stamp}.mp4")
        run_ffmpeg("-i", os.path.join(d, meta["src"]), "-i", wav_path, "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", mp4)
        res["video"] = f"/work/{req.id}/{os.path.basename(mp4)}"
    meta["last_render"] = os.path.basename(wav_path)  # улучшение качества по умолчанию берёт его
    save_meta(req.id, meta)
    return res


# ---------------------------------------------------------------- улучшение качества (voice_enhance)
# Sidon пересобирает чистый голос 48 кГц, но убирает комнату. Комнату берём из версии MossFormer2 SR (верха
# дорисованы, реверберация как в оригинале): De-Reverb выделяет из неё дорожку реверберации, и её
# подмешиваем к Sidon в разной дозе. De-Reverb живёт в своём окружении (.venv_sep) — запускаем процессом.

ENH = str(ENHANCE_DIR)
ENH_SR = 48000
ENH_PY_SEP = SEPARATOR_PYTHON
# (ключ, подпись, доля реверберации; None — MossFormer2 с EQ без Sidon)
ENH_VARIANTS = [("sidon_dry", "Sidon, сухо (без комнаты)", 0.0),
                ("room_050", "Sidon + комната ×0.5", 0.5),
                ("room_075", "Sidon + комната ×0.75", 0.75),
                ("room_100", "Sidon + комната ×1", 1.0),
                ("room_125", "Sidon + комната ×1.25", 1.25),
                ("room_150", "Sidon + комната ×1.5", 1.5),
                ("room_200", "Sidon + комната ×2", 2.0),
                ("room_300", "Sidon + комната ×3", 3.0),
                ("mossformer_eq", "MossFormer: только верха + EQ 10 кГц, без Sidon", None)]


def enh_models():
    if "sidon" not in _models:
        sys.path.insert(0, ENH)
        from sidon_enhance import Sidon
        from sr_enhance import MossSR
        _models["sidon"] = Sidon()
        _models["mossr"] = MossSR()
    return _models["sidon"], _models["mossr"]


def level_like(x, ref):
    """Громкость (RMS) как у ref, без перегруза."""
    x = x * (np.sqrt(np.mean(ref ** 2)) / max(np.sqrt(np.mean(x ** 2)), 1e-9))
    peak = np.abs(x).max()
    return x * (0.98 / peak) if peak > 0.98 else x


def fit(x, n):
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


class EnhReq(BaseModel):
    id: str
    source: str = "auto"  # auto — последний собранный результат, если есть; orig — исходник


@app.post("/api/enhance")
def enhance(req: EnhReq):
    meta = load_meta(req.id)
    src = meta.get("last_render") if req.source != "orig" else None
    return start_job(enhance_job, req.id, src or "audio.wav")


def enhance_job(job, pid, src_name):
    d = pdir(pid)
    ed = os.path.join(d, "enh")
    os.makedirs(ed, exist_ok=True)
    wav, sr = load_wav(os.path.join(d, src_name))
    mono = wav.mean(0).numpy()
    n = int(round(len(mono) * ENH_SR / sr))
    ref48 = fit(torchaudio.functional.resample(torch.from_numpy(mono), sr, ENH_SR).numpy(), n)
    take_gpu(job, "улучшение")
    try:
        drop_whisper()
        if "sidon" not in _models:
            job["message"], job["progress"] = "загружаю модели улучшения (Sidon, MossFormer2)…", 0.02
        sidon, mossr = enh_models()
        job["message"], job["progress"] = "MossFormer2: дорисовываю верха (комната остаётся)…", 0.1
        with torch.inference_mode():
            sr_out = fit(mossr(mono, sr), n)
        job["message"], job["progress"] = "Sidon: восстанавливаю чистый голос…", 0.3
        dry = fit(sidon(mono, sr), n)
        torch.cuda.empty_cache()
        sf.write(os.path.join(ed, "sr.wav"), sr_out, ENH_SR, subtype="FLOAT")
        job["message"], job["progress"] = "De-Reverb: выделяю реверберацию из оригинала…", 0.5
        r = subprocess.run([ENH_PY_SEP, os.path.join(ENH, "dereverb.py"), os.path.join(ed, "sr.wav"),
                            os.path.join(ed, "reverb.wav")], capture_output=True, text=True, encoding="utf8",
                           errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            raise RuntimeError("De-Reverb: " + (r.stderr or r.stdout)[-800:])
    finally:
        gpu.release()
    reverb = fit(sf.read(os.path.join(ed, "reverb.wav"), dtype="float32")[0], n)
    job["message"], job["progress"] = "свожу варианты…", 0.9
    variants = []
    for key, label, wet in ENH_VARIANTS:
        if wet is None:
            y = torchaudio.functional.equalizer_biquad(torch.from_numpy(sr_out), ENH_SR, 9500, -4.5, 1.0).numpy()
        else:
            y = dry + wet * reverb
        sf.write(os.path.join(ed, key + ".wav"), level_like(y, ref48), ENH_SR, subtype="PCM_24")
        variants.append({"key": key, "label": label, "url": f"/work/{pid}/enh/{key}.wav?t={int(time.time())}"})
    meta = load_meta(pid)
    meta["enh"] = {"src": src_name, "channels": int(wav.shape[0]), "variants": variants}
    save_meta(pid, meta)
    return {"src": src_name, "src_url": f"/work/{pid}/{src_name}", "variants": variants}


class EnhRenderReq(BaseModel):
    id: str
    variant: str


@app.post("/api/enhance_render")
def enhance_render(req: EnhRenderReq):
    meta = load_meta(req.id)
    d = pdir(req.id)
    enh = meta.get("enh")
    if not enh or req.variant not in [v["key"] for v in enh["variants"]]:
        raise HTTPException(400, "сначала посчитайте варианты улучшения")
    y, _ = sf.read(os.path.join(d, "enh", req.variant + ".wav"), dtype="float32")
    if enh["channels"] > 1:  # стерео исходника — тот же голос в оба канала
        y = np.stack([y] * enh["channels"], 1)
    stem = re.sub(r"[^\w\- ]", "_", os.path.splitext(meta["name"])[0])
    stamp = time.strftime("%H%M%S")
    wav_path = os.path.join(d, f"{stem}_{req.variant}_{stamp}.wav")
    sf.write(wav_path, y, ENH_SR, subtype="PCM_24")
    res = {"audio": f"/work/{req.id}/{os.path.basename(wav_path)}"}
    if meta["video"]:
        mp4 = os.path.join(d, f"{stem}_{req.variant}_{stamp}.mp4")
        run_ffmpeg("-i", os.path.join(d, meta["src"]), "-i", wav_path, "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", mp4)
        res["video"] = f"/work/{req.id}/{os.path.basename(mp4)}"
    return res


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


os.makedirs(WORK, exist_ok=True)
app.mount("/work", StaticFiles(directory=WORK), name="work")

if __name__ == "__main__":
    import uvicorn, webbrowser
    threading.Timer(2.0, lambda: webbrowser.open("http://127.0.0.1:8790")).start()
    uvicorn.run(app, host="127.0.0.1", port=8790)
