# Источники библиотек и моделей

Веса моделей и копии сторонних библиотек не распространяются в этом репозитории.
Они устанавливаются или загружаются отдельно. Условия использования и лицензии
смотрите в исходном репозитории и model card каждого компонента.

| Компонент | Источник |
|---|---|
| F5-TTS, режим speech editing | [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) |
| Русская модель ESpeech-TTS-1_RL-V2 | [ESpeech](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2) |
| Vocos 24 кГц | [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) |
| Whisper (CLI) | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) |
| faster-whisper (веб) | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| RUAccent | [Den4ikAI/ruaccent](https://github.com/Den4ikAI/ruaccent) |
| Sidon | [sarulab-speech/sidon-v0.1](https://huggingface.co/sarulab-speech/sidon-v0.1) |
| Признаки w2v-BERT | [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) |
| MossFormer2 SR 48 кГц | [alibabasglab/MossFormer2_SR_48K](https://huggingface.co/alibabasglab/MossFormer2_SR_48K) |
| ClearVoice | [modelscope/ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) |
| De-Reverb / audio-separator | [nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |
| FFmpeg | [ffmpeg.org](https://ffmpeg.org/) |

`voice_enhance/sidon_enhance.py` следует схеме инференса из демо авторов Sidon:
извлечение признаков w2v-BERT и декодирование речи в 48 кГц.
