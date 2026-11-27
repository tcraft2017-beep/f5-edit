# Дополнительное улучшение голоса

Модули входят в F5 Edit и работают независимо от других проектов.
MossFormer2 SR расширяет полосу исходника, De-Reverb выделяет его реверберацию,
Sidon восстанавливает сухой голос. Редактор смешивает голос с разной долей
реверберации. Отдельный вариант MossFormer использует EQ 9.5 кГц −4.5 дБ, Q=1.

Тестировалось на RTX 5070 под Windows. Драйвер и GPU-библиотеки подбирайте
под своё оборудование, как описано в [основной инструкции](../README_RU.md).

## Основное окружение

Сначала установите зависимости обычного редактора, затем из корня репозитория:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-enhance.txt
.\.venv\Scripts\python.exe -m pip install --no-deps clearvoice==0.1.2
.\.venv\Scripts\python.exe download_models.py --enhance
```

`clearvoice` устанавливается с `--no-deps`: его метаданные требуют старые
NumPy и SoundFile, что конфликтует с окружением редактора.
В `requirements-enhance.txt` перечислены зависимости используемого SR-пути.
Другие задачи и модели ClearVoice здесь не задействованы.

Веса находятся в `voice_enhance/models/`: `sidon/`, `w2v-bert-2.0/`,
`checkpoints/MossFormer2_SR_48K/`. Скрипт `sr_enhance.py` сохраняет исправление
загрузки весов вокодера ClearVoice (`weight_g/weight_v` → `weight`).

## Отдельное окружение De-Reverb

De-Reverb запускается отдельным процессом: `audio-separator`
и ClearVoice требуют разные версии `rotary-embedding-torch`.

```powershell
python -m venv .venv_sep
.\.venv_sep\Scripts\python.exe -m pip install --upgrade pip
```

Установите в `.venv_sep` свои совместимые GPU-сборки `torch`, `torchaudio`
и `torchvision` по официальной инструкции PyTorch. Затем:

```powershell
.\.venv_sep\Scripts\python.exe -m pip install --dry-run -r requirements-separator.txt
.\.venv_sep\Scripts\python.exe -m pip install -r requirements-separator.txt
```

У каждого окружения свои пакеты PyTorch. Общие окружения, junction-ссылки
и `.pth`-файлы с путями к другим проектам не нужны.
На Linux интерпретатор разделителя — `.venv_sep/bin/python`.
Другой интерпретатор можно задать через `F5_EDIT_SEPARATOR_PYTHON`.

Модель `dereverb_mel_band_roformer_mono_anvuew.ckpt` загружается audio-separator
при первом улучшении в `voice_enhance/models/separator/`.
Нужен интернет. При несовместимости CUDA, PyTorch или библиотек модели
потребуется согласовать версии; полная установка на другом GPU и ОС
отдельно не проверялась.

## Использование

Запустите редактор и загрузите запись. В блоке «Улучшение качества» выберите
исходник или собранную правку, нажмите «Посчитать варианты», прослушайте
варианты и нажмите «Собрать с выбранным вариантом».

Sidon удаляет реверберацию; варианты с «комнатой» возвращают выделенную
из исходника дорожку. Это может менять тембр и пространство — подбирайте на слух.
Промежуточные файлы — `work/<id>/enh/`.

Отдельные утилиты (из корня проекта):

```powershell
.\.venv\Scripts\python.exe voice_enhance/sidon_enhance.py "voice.wav"
.\.venv\Scripts\python.exe voice_enhance/sr_enhance.py "voice.wav" --eq 9500:-4.5:1.0
.\.venv_sep\Scripts\python.exe voice_enhance/dereverb.py "voice.wav" "reverb.wav"
```
