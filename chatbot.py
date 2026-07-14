"""
chatbot.py
A simple RAG chatbot that:
1. Embeds the user's question with Gemini
2. Retrieves the most relevant chunks from ChromaDB
3. Feeds those chunks + question to a Gemini chat model
4. Prints the answer

Run:
    python chatbot.py
"""

import os
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

EMBED_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "models/gemini-2.5-flash"
DB_PATH = "chroma_db"
COLLECTION_NAME = "rag_chatbot"
TOP_K = 3

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION_NAME)
chat_model = genai.GenerativeModel(CHAT_MODEL)

conversation_history = []


def embed_query(query):
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=query,
        task_type="RETRIEVAL_QUERY",
    )
    return result["embedding"]


def retrieve_context(query, top_k=TOP_K):
    query_embedding = embed_query(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    return chunks, sources


def build_prompt(query, chunks, history):
    context = "\n\n---\n\n".join(chunks)
    history_text = ""
    if history:
        history_text = "\n".join(
            [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in history[-3:]]
        )
    #print(f"Context:\n{context}\n")
    prompt = f"""You are a helpful assistant for Acme Robotics. Answer the user's
question using ONLY the context below. If the answer is not contained in the
context, say "I don't have that information in my knowledge base."

Conversation so far:
{history_text}

Context:
{context}

Question: {query}

Answer:"""
    return prompt


def ask(query):
    chunks, sources = retrieve_context(query)
    prompt = build_prompt(query, chunks, conversation_history)
    response = chat_model.generate_content(prompt)
    answer = response.text.strip()
    conversation_history.append({"user": query, "assistant": answer})
    return answer, sources


def main():
    print("RAG Chatbot ready. Ask a question about Acme Robotics (type 'exit' to quit, 'reset' to clear memory).")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "reset":
            conversation_history.clear()
            print("Conversation memory cleared.")
            continue
        if not user_input:
            continue

        answer, sources = ask(user_input)
        print(f"\nAssistant: {answer}")
        print(f"(Sources: {', '.join(set(sources))})")


if __name__ == "__main__":
    main()
