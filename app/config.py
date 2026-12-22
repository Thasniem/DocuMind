from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VECTORSTORE_DIR = BASE_DIR / "data" / "vectorstore"

# Supported document formats
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

# Text chunking configuration
CHUNK_SIZE = 40
CHUNK_OVERLAP = 8

# Create required directories automatically
for directory in [UPLOAD_DIR, PROCESSED_DIR, VECTORSTORE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)