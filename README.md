# PersonalGPT

A local AI assistant that learns continuously from PDFs using Qwen3-4B, Ollama, ChromaDB and LangChain.

## Features

- PDF ingestion
- Automatic learning from new PDFs
- Qwen3-4B local inference
- Chroma vector database
- Source citations
- Multi-document reasoning
- Watchdog automation
- Works completely offline

---

## Architecture

PDF
↓
PyMuPDF
↓
Chunking
↓
Embeddings
↓
ChromaDB
↓
Retriever
↓
Qwen3-4B
↓
Answer

---

## Installation

### Clone repository

```bash
git clone https://github.com/username/PersonalGPT.git

cd PersonalGPT
```

### Create virtual environment

Windows

```bash
python -m venv env

env\Scripts\activate
```

Linux

```bash
python -m venv env

source env/bin/activate
```

---

## Install dependencies

```bash
pip install -r requirements.txt
```

---

## Install Ollama

Download:

https://ollama.com/download

Pull model:

```bash
ollama pull qwen3:4b
```

---

## Add PDFs

Place PDFs inside:

```
data/pdfs/
```

---

## Ingest PDFs

```bash
python app/ingest.py
```

---

## Start watcher

```bash
python app/watcher.py
```

---

## Start chat

```bash
python app/chat.py
```

---

## Example

Question:

```
What is NLP?
```

Answer:

```
Natural language processing is all about making computers understand and manipulate human languages.
```

Source:

```
NLP-notes.pdf
```

---

## Folder Structure

```
PersonalGPT/
│
├── app/
├── data/
├── frontend/
├── vectordb/
├── requirements.txt
├── README.md
└── .env
```

---

## Future Improvements

- Streamlit UI
- Hybrid search
- Chat memory
- FastAPI backend
- NotebookLM-style interface
- Feedback learning

---

## License

MIT