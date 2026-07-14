"""
ingest.py
Loads text files from data/, splits them into chunks, embeds them with
Gemini's embedding model, and stores everything in a local ChromaDB collection.

Run this once (and again any time you change files in data/):
    python ingest.py
"""

import os
import glob
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

DATA_DIR = "data"
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50
EMBED_MODEL = "models/gemini-embedding-001"  # Gemini embedding model
DB_PATH = "chroma_db"
COLLECTION_NAME = "rag_chatbot"


def load_documents(data_dir):
    docs = []
    for filepath in glob.glob(os.path.join(data_dir, "*.txt")):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append({"source": os.path.basename(filepath), "text": text})
    return docs


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def embed_text(text, task_type="RETRIEVAL_DOCUMENT", title=None):
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=text,
        task_type=task_type,
        title=title,
    )
    return result["embedding"]


def main():
    print("Loading documents from:", DATA_DIR)
    docs = load_documents(DATA_DIR)
    print(f"Found {len(docs)} document(s).")

    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    ids, embeddings, metadatas, texts = [], [], [], []
    chunk_id = 0

    for doc in docs:
        chunks = chunk_text(doc["text"])
        print(f"  {doc['source']} -> {len(chunks)} chunk(s)")
        for chunk in chunks:
            embedding = embed_text(chunk, task_type="RETRIEVAL_DOCUMENT", title=doc["source"])
            ids.append(str(chunk_id))
            embeddings.append(embedding)
            metadatas.append({"source": doc["source"]})
            texts.append(chunk)
            chunk_id += 1

    collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=texts)
    print(f"Stored {chunk_id} chunks in ChromaDB at '{DB_PATH}/'.")
    print("Ingestion complete. You can now run: python chatbot.py")


if __name__ == "__main__":
    main()
