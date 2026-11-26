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
