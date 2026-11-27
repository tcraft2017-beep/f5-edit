"""Download editing models; --enhance also downloads optional enhancement weights."""
import argparse
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
FILES = [
    ("ESpeech/ESpeech-TTS-1_RL-V2", "vocab.txt", "models/espeech"),
    ("ESpeech/ESpeech-TTS-1_RL-V2", "espeech_tts_rlv2.pt", "models/espeech"),
    ("charactr/vocos-mel-24khz", "config.yaml", "models/vocos"),
    ("charactr/vocos-mel-24khz", "pytorch_model.bin", "models/vocos"),
]
ENHANCE_FILES = [
    ("sarulab-speech/sidon-v0.1", "feature_extractor_cuda.pt", "voice_enhance/models/sidon"),
    ("sarulab-speech/sidon-v0.1", "decoder_cuda.pt", "voice_enhance/models/sidon"),
    ("facebook/w2v-bert-2.0", "preprocessor_config.json", "voice_enhance/models/w2v-bert-2.0"),
    *[("alibabasglab/MossFormer2_SR_48K", name, "voice_enhance/models/checkpoints/MossFormer2_SR_48K")
      for name in ("last_best_checkpoint", "last_best_checkpoint_g.pt", "last_best_checkpoint_m.pt")],
]


def download(files, attempts=5):
    for repo, filename, subdir in files:
        for attempt in range(attempts):
            try:
                path = hf_hub_download(repo, filename, local_dir=str(HERE / subdir))
                print("ok", path, flush=True)
                break
            except Exception:
                if attempt + 1 == attempts:
                    raise
                print(f"retry {filename}: {attempt + 1}/{attempts}", flush=True)
                time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enhance", action="store_true", help="also download Sidon and MossFormer weights")
    args = parser.parse_args()
    download(FILES + (ENHANCE_FILES if args.enhance else []))


if __name__ == "__main__":
    main()
