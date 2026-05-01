import os

# Path to the folder containing your audio library (.mp3 files)
AUDIO_FOLDER = "audios"

# Path where the index files will be saved
INDEX_FOLDER = "index"

# Number of top results to return for each query
TOP_K = 20

# Minimum similarity score (0.0 to 1.0) to include in results
# 0.0 means show all TOP_K results
MIN_SCORE = 0.0

# Port for the Gradio web application
APP_PORT = 7860

# Dimensions for resemblyzer embeddings
EMBEDDING_DIM = 256

# Ensure directories exist
os.makedirs(AUDIO_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)

# Paths for generated index files
EMBEDDINGS_PATH = os.path.join(INDEX_FOLDER, "embeddings.npy")
FILENAMES_PATH = os.path.join(INDEX_FOLDER, "filenames.json")
FAISS_INDEX_PATH = os.path.join(INDEX_FOLDER, "faiss.index")
METADATA_PATH = os.path.join(INDEX_FOLDER, "metadata.json")
