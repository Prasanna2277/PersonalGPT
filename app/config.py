PDF_FOLDER="data/pdfs"
DB_FOLDER="vectordb"
MODEL_NAME="qwen3:4b"
EMBED_MODEL="all-MiniLM-L6-v2"
import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHROMA_PATH = os.getenv("CHROMA_PATH")
PDF_PATH = os.getenv("PDF_PATH")