import csv
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


DATASET_DIR = Path(__file__).resolve().parent.parent / "UrbanSound8K"
CSV_PATH = DATASET_DIR / "metadata" / "UrbanSound8K.csv"
AUDIO_DIR = DATASET_DIR / "audio"

SAMPLE_RATE = 16_000           
CLIP_SAMPLES = 4 * SAMPLE_RATE
MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=64, center=False,
)


def load_log_mel(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    waveform = waveform[:CLIP_SAMPLES]
    valid_frames = 1 + (waveform.numel() - MEL.n_fft) // MEL.hop_length
    waveform = torch.nn.functional.pad(waveform, (0, CLIP_SAMPLES - waveform.numel()))
    return MEL(waveform).clamp_min(1e-10).log().unsqueeze(0), valid_frames


def load_samples():
    with open(CSV_PATH, newline="", encoding="utf-8") as file:
        samples = list(csv.DictReader(file))

    for row in samples:
        row["fold"] = int(row["fold"])
        row["classID"] = int(row["classID"])
        row["path"] = AUDIO_DIR / f"fold{row['fold']}" / row["slice_file_name"]
    return samples


def split_samples(samples, test_fold=1, validation_fold=2):
    test = [row for row in samples if row["fold"] == test_fold]
    test_sources = {row["fsID"] for row in test}
    validation = [
        row for row in samples
        if row["fold"] == validation_fold and row["fsID"] not in test_sources
    ]
    held_out_sources = test_sources | {row["fsID"] for row in validation}
    train = [
        row for row in samples
        if row["fold"] not in (test_fold, validation_fold) and row["fsID"] not in held_out_sources
    ]
    return {"train": train, "validation": validation, "test": test}
