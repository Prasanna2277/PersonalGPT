import ollama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Load vector database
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

    # Retrieve relevant chunks
    docs_with_score = db.similarity_search_with_score(
        q,
        k=5
    )

    context = ""
    sources = []

    for doc, score in docs_with_score:
        context += doc.page_content + "\n\n"
        sources.append(doc.metadata["source"])

    sources = list(set(sources))

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the provided context.
If the answer is not present in the context, say:

"I don't know based on the uploaded documents."

-----------------------
CONTEXT
-----------------------

{context}

-----------------------
QUESTION
-----------------------

{q}

-----------------------
ANSWER
-----------------------
"""

    try:

        response = ollama.chat(
            model="qwen3:4b",
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0.2
            }
        )

        answer = response["message"]["content"]

        print("\nAssistant:\n")
        print(answer)

        print("\nSources:")
        for source in sources:
            print("-", source)

        print("\n" + "="*60 + "\n")

    except Exception as e:
        print("\nError:", e)