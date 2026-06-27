from pathlib import Path
import fitz  # PyMuPDF

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------
# Project Paths
# ---------------------------------------------------

# PersonalGPT/
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_FOLDER = BASE_DIR / "data" / "pdfs"
VECTOR_DB = BASE_DIR / "vectordb"

# Create folders if they don't exist
PDF_FOLDER.mkdir(parents=True, exist_ok=True)
VECTOR_DB.mkdir(parents=True, exist_ok=True)

print(f"Project Directory : {BASE_DIR}")
print(f"PDF Folder        : {PDF_FOLDER}")
print(f"Vector DB         : {VECTOR_DB}")

# ---------------------------------------------------
# Embedding Model
# ---------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------------------------------
# Chroma Database
# ---------------------------------------------------

db = Chroma(
    persist_directory=str(VECTOR_DB),
    embedding_function=embeddings
)

# ---------------------------------------------------
# Text Splitter
# ---------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# ---------------------------------------------------
# Check PDFs
# ---------------------------------------------------

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

if not pdf_files:
    print("\nNo PDF files found in:")
    print(PDF_FOLDER)
    exit()

print(f"\nFound {len(pdf_files)} PDF(s).\n")

# ---------------------------------------------------
# Process PDFs
# ---------------------------------------------------

total_chunks = 0

for pdf_file in pdf_files:

    print(f"Processing: {pdf_file.name}")

    try:
        pdf = fitz.open(pdf_file)

        text = ""

        for page in pdf:
            text += page.get_text()

        pdf.close()

        if not text.strip():
            print("Skipped (empty PDF)")
            continue

        chunks = splitter.split_text(text)

        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": pdf_file.name
                }
            )
            for chunk in chunks
        ]

        db.add_documents(documents)

        total_chunks += len(documents)

        print(f"Added {len(documents)} chunks")

    except Exception as e:
        print(f"Error processing {pdf_file.name}: {e}")

print("\n--------------------------------")
print("Knowledge Base Updated Successfully")
print(f"PDFs Processed : {len(pdf_files)}")
print(f"Chunks Added   : {total_chunks}")
print("--------------------------------")