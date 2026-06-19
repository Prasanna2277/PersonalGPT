import ollama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Load vector DB
db = Chroma(
    persist_directory="vectordb",
    embedding_function=embeddings
)

print("\n===== PersonalGPT =====")
print("Type 'exit' to quit.\n")

while True:

    q = input("You: ")

    if q.lower() == "exit":
        break

    # Retrieve more chunks
    docs = db.max_marginal_relevance_search(
        q,
        k=8,
        fetch_k=30
    )

    context = ""
    sources = []

    for doc in docs:

        context += doc.page_content + "\n\n"

        if "source" in doc.metadata:
            sources.append(doc.metadata["source"])

    sources = list(set(sources))

    prompt = f"""
Use ONLY the information provided below.

Context:
{context}

Question:
{q}

Give a direct answer.
If the answer is unavailable in the context, say:
"I don't know based on the uploaded documents."
"""

    try:

        response = ollama.chat(
            model="qwen3:4b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0.1
            }
        )

        answer = response["message"]["content"]

        print("\nAssistant:\n")
        print(answer)

        print("\nSources:")

        for s in sources:
            print("-", s)

        print("\n" + "=" * 60)

    except Exception as e:
        print("Error:", e)