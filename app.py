import gradio as gr
import os
import json
import numpy as np
import faiss
import config
from resemblyzer import VoiceEncoder, preprocess_wav
from pydub import AudioSegment
import io
import subprocess
from datetime import datetime
import time

# Global variables to hold the resources
INDEX = None
FILENAMES = None
ENCODER = None
METADATA = None

def load_resources():
    """
    Loads FAISS index, filenames, and metadata from disk.
    """
    global INDEX, FILENAMES, ENCODER, METADATA
    
    status = ""
    try:
        if os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.FILENAMES_PATH):
            INDEX = faiss.read_index(config.FAISS_INDEX_PATH)
            with open(config.FILENAMES_PATH, 'r') as f:
                FILENAMES = json.load(f)
            
            if os.path.exists(config.METADATA_PATH):
                with open(config.METADATA_PATH, 'r') as f:
                    METADATA = json.load(f)
            status = f"✅ Index loaded: {len(FILENAMES)} files. Last built: {METADATA.get('last_build_time', 'Unknown')}"
        else:
            status = "⚠️ Index not found. Please click 'Re-index Library' to start."
            
        if ENCODER is None:
            # We don't load encoder here to avoid blocking startup
            pass
            
    except Exception as e:
        status = f"❌ Error loading index: {e}"
    
    return status

def get_encoder():
    global ENCODER
    if ENCODER is None:
        print("Loading resemblyzer VoiceEncoder...")
        ENCODER = VoiceEncoder()
    return ENCODER

def search_audio(audio_path):
    """
    Helper function to perform search and return raw result data.
    """
    global INDEX, FILENAMES
    
    if audio_path is None or INDEX is None or FILENAMES is None:
        return []

    try:
        encoder = get_encoder()
        
        # Load and preprocess
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        
        # Get raw data as numpy array
        samples = np.array(audio.get_array_of_samples()).astype(np.float32)
        # Normalize to [-1, 1]
        if audio.sample_width == 2:
            samples /= 32768.0
        elif audio.sample_width == 4:
            samples /= 2147483648.0
        
        wav = preprocess_wav(samples)
        query_embed = encoder.embed_utterance(wav).reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_embed)
        
        # Search
        distances, indices = INDEX.search(query_embed, config.TOP_K)
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1: continue
            score = float(dist) * 100
            if score < config.MIN_SCORE: continue
            
            filename = FILENAMES[idx]
            file_path = os.path.abspath(os.path.join(config.AUDIO_FOLDER, filename))
            
            results.append({
                "rank": i + 1,
                "filename": filename,
                "score": round(score, 1),
                "path": file_path
            })
        return results
    except Exception as e:
        print(f"Search error: {e}")
        return []

def reindex_library():
    """
    Runs the build_index.py script as a subprocess.
    """
    try:
        process = subprocess.run(["python", "build_index.py"], capture_output=True, text=True)
        if process.returncode == 0:
            status = load_resources()
            return status, "Re-indexing successful!"
        else:
            return "❌ Re-indexing failed.", f"Error: {process.stderr}"
    except Exception as e:
        return "❌ Error running re-index.", str(e)

# Initialize
init_status = load_resources()

# UI Definition
with gr.Blocks(title="Mani Audio Matcher") as demo:
    gr.Markdown("# 🎧 Mani Audio Matcher")
    
    with gr.Row():
        status_md = gr.Markdown(init_status)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload Target Audio")
            input_audio = gr.Audio(label="Upload or Record Audio", type="filepath")
            
            with gr.Accordion("Settings", open=False):
                top_k_slider = gr.Slider(minimum=1, maximum=100, value=config.TOP_K, step=1, label="Top K Results")
                min_score_slider = gr.Slider(minimum=0, maximum=100, value=config.MIN_SCORE, step=5, label="Min Similarity %")
            
            reindex_btn = gr.Button("🔄 Re-index Library", variant="secondary")
            reindex_output = gr.Markdown("")
            
        with gr.Column(scale=2):
            gr.Markdown("### 2. Similarity Results")
            
            @gr.render(inputs=[input_audio, top_k_slider, min_score_slider])
            def render_results(audio_path, k, min_s):
                config.TOP_K = int(k)
                config.MIN_SCORE = float(min_s)
                
                if audio_path is None:
                    gr.Markdown("#### 📥 Upload an audio file to see matches.")
                    return
                
                if INDEX is None:
                    gr.Markdown("### ❌ Index not loaded. Please build the index first.")
                    return

                results = search_audio(audio_path)
                
                if not results:
                    gr.Markdown("#### 🔍 No matches found above the threshold.")
                    return
                
                gr.Markdown(f"#### Found {len(results)} matches")
                
                for res in results:
                    color = "#4CAF50" if res['score'] > 80 else "#FFA000" if res['score'] > 50 else "#f44336"
                    with gr.Column(variant="panel"):
                        with gr.Row():
                            with gr.Column(scale=4):
                                gr.Markdown(f"**RANK #{res['rank']}** — {res['filename']}")
                            with gr.Column(scale=1):
                                gr.Markdown(f"<div style='text-align: right; font-weight: bold; color: {color}; font-size: 1.2em;'>{res['score']}%</div>")
                        
                        gr.HTML(f"""
                        <div style='background-color: #f5f5f5; height: 6px; width: 100%; border-radius: 3px; margin-bottom: 10px; overflow: hidden;'>
                            <div style='background-color: {color}; height: 100%; width: {res['score']}%; border-radius: 3px;'></div>
                        </div>
                        """)
                        
                        gr.Audio(res['path'], label=None, show_label=False, container=False)
            
    # Event Handlers
    reindex_btn.click(
        fn=reindex_library,
        outputs=[status_md, reindex_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1", 
        server_port=config.APP_PORT, 
        allowed_paths=[os.path.abspath(config.AUDIO_FOLDER)],
        theme=gr.themes.Soft(primary_hue="blue")
    )
