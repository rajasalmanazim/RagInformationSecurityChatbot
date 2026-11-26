---
title: SecureTutor RAG Assistant
emoji: 🔐
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# SecureTutor - RAG Assistant for Information Security

A Retrieval-Augmented Generation (RAG) assistant that answers questions **only** from my own documents on Information Security and Cryptography.

## Pipeline
4 file types -> Load -> Chunk + Embed -> ChromaDB -> Retrieval -> System prompt -> Banned words -> Gradio app

| Stage | Implementation |
|---|---|
| File types | PDF, DOCX, TXT/MD, CSV (one loader each) |
| Load | Keeps source file name and page / row number |
| Chunk + Embed | 800-character chunks, 100 overlap, `all-MiniLM-L6-v2` |
| ChromaDB | Persistent collection in `chroma_db/`; `upsert` with stable IDs and delete-by-source, so re-uploading never duplicates |
| Retrieval | Top-4 chunks, cosine similarity threshold 0.25; below it the bot says it could not find the answer |
| System prompt | Answer only from context, cite the source, stay short, say "I don't know" otherwise |
| Banned words | `banned_words.txt` checked on the question and the answer; polite refusal if matched |
| UI | Gradio: file upload, Ingest button, knowledge-base table, chat box, retrieved-chunks panel |
| LLM | Groq (`openai/gpt-oss-20b`); key is read from the `GROQ_API_KEY` environment variable |

## Run locally
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
set GROQ_API_KEY=your_key
python app.py
```

## Deploy on Hugging Face Spaces
1. Create a new Space with the Gradio SDK.
2. Upload `app.py`, `requirements.txt`, `banned_words.txt`, `README.md` and the `sample_docs/` folder.
3. In Settings -> Secrets add `GROQ_API_KEY`.

## Sample documents
`sample_docs/` has one file of each type: `cia_triad.txt`, `authentication_and_malware.docx`, `cryptography_basics.pdf`, `security_glossary.csv`. They are written by me and contain no private data.

## Limitations
- No OCR, so scanned PDFs are not supported.
- Answer quality depends on retrieval; very short or vague questions may be refused.
