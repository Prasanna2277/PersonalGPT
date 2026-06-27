from pathlib import Path
import ollama

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ======================================================
# Project Paths
# ======================================================

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB = BASE_DIR / "vectordb"

# ======================================================
# Embedding Model
# ======================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ======================================================
# Load Vector Database
# ======================================================

db = Chroma(
    persist_directory=str(VECTOR_DB),
    embedding_function=embeddings
)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20
    }
)

print("=" * 70)
print("               PersonalGPT")
print("=" * 70)
print("Vector DB :", VECTOR_DB)
print("Documents :", db._collection.count())
print("=" * 70)
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    # --------------------------------------------------
    # Retrieve Relevant Documents
    # --------------------------------------------------

    docs = retriever.invoke(question)

    if not docs:
        print("\nAssistant:\n")
        print("I don't know based on the uploaded documents.\n")
        continue

    context = "\n\n".join(doc.page_content for doc in docs)

    sources = sorted(
        list(
            set(
                doc.metadata.get("source", "Unknown")
                for doc in docs
            )
        )
    )

    prompt = f"""
You are PersonalGPT.

You answer questions ONLY using the CONTEXT below.

Rules:
- Do NOT use outside knowledge.
- If the answer exists in the context, answer clearly.
- If possible, mention Article numbers, Acts, Sections or important points.
- If the answer does not exist in the context, reply exactly:

I don't know based on the uploaded documents.

========================
CONTEXT
========================

{context}

========================
QUESTION
========================

{question}

========================
ANSWER
========================
"""

    try:

        response = ollama.chat(
            model="qwen3:4b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. "
                        "Answer ONLY using the supplied context. "
                        "If the answer is present in the context, never say you don't know."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0,
                "top_p": 0.9,
                "num_predict": 512
            }
        )

        answer = response["message"]["content"].strip()

        print("\nAssistant:\n")
        print(answer)

        print("\nSources:")
        for src in sources:
            print(f"- {src}")

        print("\n" + "=" * 70 + "\n")

    except Exception as e:
        print("\nError:")
        print(e)