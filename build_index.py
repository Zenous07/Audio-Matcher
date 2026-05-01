import os
import json
import numpy as np
import faiss
from tqdm import tqdm
from resemblyzer import VoiceEncoder, preprocess_wav
from pydub import AudioSegment
import config
import time
from datetime import datetime
import io

def build_index():
    """
    Scans the audio folder, extracts voice embeddings, and builds a FAISS index.
    """
    # Initialize encoder
    print("Loading resemblyzer VoiceEncoder (one-time download if not present)...")
    encoder = VoiceEncoder()
    
    # Scan for files
    if not os.path.exists(config.AUDIO_FOLDER):
        os.makedirs(config.AUDIO_FOLDER)
        print(f"Created {config.AUDIO_FOLDER} directory. Please add .mp3 files and run again.")
        return

    audio_files = [f for f in os.listdir(config.AUDIO_FOLDER) if f.lower().endswith(('.mp3', '.wav'))]
    if not audio_files:
        print(f"No audio files (.mp3, .wav) found in {config.AUDIO_FOLDER}")
        return
    
    embeddings = []
    filenames = []
    skipped_files = []
    
    start_time = time.time()
    
    for filename in tqdm(audio_files, desc="Indexing audio library"):
        file_path = os.path.join(config.AUDIO_FOLDER, filename)
        try:
            # Convert to wav in-memory using pydub
            audio = AudioSegment.from_file(file_path)
            # Resemblyzer expects mono, 16kHz
            audio = audio.set_frame_rate(16000).set_channels(1)
            
            # Get raw data as numpy array
            samples = np.array(audio.get_array_of_samples()).astype(np.float32)
            # Normalize to [-1, 1] if 16-bit
            if audio.sample_width == 2:
                samples /= 32768.0
            elif audio.sample_width == 4:
                samples /= 2147483648.0
            
            # Preprocess and encode
            wav = preprocess_wav(samples)
            embed = encoder.embed_utterance(wav)
            
            embeddings.append(embed)
            filenames.append(filename)
        except Exception as e:
            print(f"\n[Error] Skipping {filename}: {e}")
            skipped_files.append({"filename": filename, "error": str(e)})
            
    if not embeddings:
        print("No valid embeddings were extracted. Index not created.")
        return
        
    embeddings = np.array(embeddings).astype('float32')
    
    # Normalize for cosine similarity (Inner Product on normalized vectors)
    faiss.normalize_L2(embeddings)
    
    # Build FAISS index
    index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
    index.add(embeddings)
    
    # Save outputs
    os.makedirs(config.INDEX_FOLDER, exist_ok=True)
    np.save(config.EMBEDDINGS_PATH, embeddings)
    with open(config.FILENAMES_PATH, 'w') as f:
        json.dump(filenames, f, indent=2)
    faiss.write_index(index, config.FAISS_INDEX_PATH)
    
    # Save metadata
    metadata = {
        "total_files": len(filenames),
        "skipped_files_count": len(skipped_files),
        "skipped_details": skipped_files,
        "last_build_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "time_taken_seconds": round(time.time() - start_time, 2)
    }
    with open(config.METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
        
    print(f"\n{'='*40}")
    print(f"Indexing Complete!")
    print(f"Files indexed: {len(filenames)}")
    print(f"Files skipped: {len(skipped_files)}")
    print(f"Time taken: {metadata['time_taken_seconds']}s")
    print(f"{'='*40}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build acoustic index for audio library")
    parser.add_argument("--folder", help="Override default audio directory")
    args = parser.parse_args()
    
    if args.folder:
        config.AUDIO_FOLDER = args.folder
        
    build_index()
