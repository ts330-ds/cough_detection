import os
import json
import subprocess
import pandas as pd
from pathlib import Path

FFMPEG_PATH = "/usr/local/bin/ffmpeg"  # full path to ffmpeg
DATASET_PATH = Path("dataset")
PROJECT_ROOT = Path(".")  # root folder of project

records = []

# Create a case-insensitive map of available WEBM files
webm_files = {f.stem.lower(): f for f in DATASET_PATH.glob("*.webm")}
print(type(webm_files))

for json_file in DATASET_PATH.glob("*.json"):
    stem_lower = json_file.stem.lower()

    if stem_lower not in webm_files:
        print(f"⚠️ Missing .webm for {json_file.name}, skipping")
        continue

    webm_file = webm_files[stem_lower]
    wav_file = DATASET_PATH / f"{json_file.stem}.wav"

    # Convert to WAV if not already done
    if not wav_file.exists():
        subprocess.run(
            [FFMPEG_PATH, "-i", str(webm_file), "-ar", "16000", "-ac", "1", str(wav_file)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

    # Load JSON metadata
    with open(json_file) as f:
        metadata = json.load(f)

    metadata["wav_path"] = str(wav_file.resolve())
    records.append(metadata)

# Create DataFrame
df = pd.DataFrame(records)

# Save CSV to project root
csv_file = PROJECT_ROOT / "cough_dataset.csv"
df.to_csv(csv_file, index=False)
print(f"✅ CSV saved at root folder: {csv_file.resolve()}")
