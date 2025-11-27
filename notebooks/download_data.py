
import os
import soundfile as sf
from datasets import load_dataset, Audio
from tqdm import tqdm

# Config
DATASET_NAME = "PolyAI/minds14"
SUBSET = "en-US"
OUTPUT_DIR = "../data/raw/minds14"

def download_and_save():
    print(f"Downloading {DATASET_NAME} ({SUBSET})...")
    dataset = load_dataset(DATASET_NAME, SUBSET, split="train")
    # Disable decoding to avoid torchaudio/torchcodec issues
    dataset = dataset.cast_column("audio", Audio(decode=False))
    
    print(f"Saving to {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save metadata
    # Convert to pandas for CSV saving, excluding audio column
    df = dataset.remove_columns(["audio"]).to_pandas()
    
    # Add path column to metadata so we can link back to files
    # We need to ensure the path in CSV matches where we save the files
    # The original 'path' in dataset might be absolute or relative to cache
    # Let's update it to be relative to our raw directory
    
    saved_filenames = []
    for i, item in enumerate(dataset):
        audio_path = item["path"]
        filename = os.path.basename(audio_path) if audio_path else f"audio_{i}.wav"
        saved_filenames.append(filename)
    
    df["path"] = saved_filenames
    df.to_csv(f"{OUTPUT_DIR}/metadata.csv", index=False)
    
    # Save audio files
    print(f"Saving audio files to {OUTPUT_DIR}...")
    for i, item in tqdm(enumerate(dataset), total=len(dataset)):
        audio_data = item["audio"] # dict with 'bytes' and 'path'
        filename = saved_filenames[i]
        save_path = os.path.join(OUTPUT_DIR, filename)
        
        # If we have bytes, write them directly (it's likely wav/mp3/flac)
        if "bytes" in audio_data and audio_data["bytes"]:
            with open(save_path, "wb") as f:
                f.write(audio_data["bytes"])
        else:
            # Fallback: if no bytes, try to read from path (if local)
            # But with decode=False, we usually get bytes for remote datasets
            print(f"Warning: No bytes for {filename}")
        
    print("Download and save complete!")

if __name__ == "__main__":
    download_and_save()
