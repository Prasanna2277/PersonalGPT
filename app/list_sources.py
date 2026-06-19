from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="vectordb",
    embedding_function=embeddings
)

data = db.get()

sources = set()

for meta in data["metadatas"]:
    sources.add(meta["source"])

print("\nKnowledge Base PDFs:\n")

for s in sorted(sources):
    print("-", s)

print("\nTotal PDFs:", len(sources))
print("Total Chunks:", len(data["documents"]))