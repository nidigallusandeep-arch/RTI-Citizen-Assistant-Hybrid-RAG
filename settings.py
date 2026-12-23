from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FOLDER = BASE_DIR / "data"
DB_PATH = BASE_DIR / "RTI_qdrant_hybrid"
COLLECTION_NAME = "rti_act_hybrid"
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
