import streamlit as st
import ollama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db=Chroma(
persist_directory="vectordb",
embedding_function=embeddings
)

st.title("PersonalGPT")

question=st.text_input("Ask")

if question:

    docs=db.similarity_search(question,k=5)

    context="\n".join(
        [d.page_content for d in docs]
    )

    prompt=f"{context}\n\n{question}"

    response=ollama.chat(
        model="qwen3:4b",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    st.write(response['message']['content'])