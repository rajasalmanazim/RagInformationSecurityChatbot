# SecureTutor - RAG Assistant for Information Security

A Retrieval-Augmented Generation (RAG) assistant that answers questions only from my own documents on Information Security and Cryptography.

## Pipeline
4 file types -> Load -> Chunk + Embed -> ChromaDB -> Retrieval -> System prompt -> Banned words -> Streamlit app

| Stage | Implementation |
|---|---|
| File types | PDF, DOCX, TXT/MD, CSV (one loader each) |
| Load | Keeps source file name and page / row number |
| Chunk + Embed | 800-character chunks, 100 overlap, all-MiniLM-L6-v2 |
| ChromaDB | Persistent collection in chroma_db/; upsert with stable IDs and delete-by-source, so re-uploading never duplicates |
| Retrieval | Top-4 chunks, cosine similarity threshold 0.25; below it the bot says it could not find the answer |
| System prompt | Answer only from context, cite the source, stay short, say "I don't know" otherwise |
| Banned words | banned_words.txt checked on the question and the answer; polite refusal if matched |
| UI | Streamlit: file upload, Ingest button, knowledge-base table, chat box, retrieved-chunks panel |
| LLM | Groq (openai/gpt-oss-20b); key read from Streamlit secrets (GROQ_API_KEY) |

## Run locally

Create .streamlit/secrets.toml with: GROQ_API_KEY = "your_key"


## Deploy on Streamlit Community Cloud
1. Push the project to a public GitHub repo (without secrets.toml).
2. Deploy the repo on Streamlit Community Cloud with app.py as the main file.
3. In Advanced settings -> Secrets, add: GROQ_API_KEY = "your_key"

## Sample documents
sample_docs/ has one file of each type: cia_triad.txt, authentication_and_malware.docx, cryptography_basics.pdf, security_glossary.csv. They are written by me and contain no private data.

## Limitations
- No OCR, so scanned PDFs are not supported.
- Very short or vague questions may be refused.
