import os
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db=Chroma(
    persist_directory="vectordb",
    embedding_function=embeddings
)

splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

folder="data/pdfs"

for file in os.listdir(folder):

    if file.endswith(".pdf"):

        pdf=fitz.open(os.path.join(folder,file))

        text=""

        for page in pdf:
            text+=page.get_text()

        chunks=splitter.split_text(text)

        docs=[]

        for i,c in enumerate(chunks):

            docs.append(
                Document(
                    page_content=c,
                    metadata={"source":file}
                )
            )

        db.add_documents(docs)

print("Done")