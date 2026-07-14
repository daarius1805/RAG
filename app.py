"""
app.py
A simple Streamlit web front end for the Gemini RAG chatbot.

Run:
    streamlit run app.py

Make sure you have already run "python ingest.py" once to build the
ChromaDB vector store before starting this app.
"""

import os
import streamlit as st
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "models/gemini-2.5-flash"
DB_PATH = "chroma_db"
COLLECTION_NAME = "rag_chatbot"
TOP_K = 3

st.set_page_config(page_title="Acme Robotics RAG Chatbot", page_icon="🤖", layout="centered")


@st.cache_resource
def init_clients():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        st.error("GOOGLE_API_KEY not found. Add it to your .env file and restart the app.")
        st.stop()
    genai.configure(api_key=api_key)

    try:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        st.error("No vector database found. Run 'python ingest.py' first, then restart this app.")
        st.stop()

    chat_model = genai.GenerativeModel(CHAT_MODEL)
    return collection, chat_model


collection, chat_model = init_clients()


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
        recent = history[-3:]
        history_text = "\n".join(
            [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in recent]
        )

    prompt = f"""You are a helpful assistant for Acme Robotics. Answer the user's
question using ONLY the context below. If the answer is not contained in the
context, say "I don\'t have that information in my knowledge base."

Conversation so far:
{history_text}

Context:
{context}

Question: {query}

Answer:"""
    return prompt


def ask(query, history):
    chunks, sources = retrieve_context(query)
    prompt = build_prompt(query, chunks, history)
    response = chat_model.generate_content(prompt)
    answer = response.text.strip()
    return answer, chunks, sources


# ---------- UI ----------

st.title("🤖 Acme Robotics RAG Chatbot")
st.caption("Ask questions about Acme Robotics. Answers are grounded in the documents in data/ via retrieval-augmented generation.")

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"user":.., "assistant":..}

with st.sidebar:
    st.header("Settings")
    show_sources = st.checkbox("Show retrieved chunks (debug view)", value=False)
    if st.button("Reset conversation"):
        st.session_state.history = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Try asking:**")
    st.markdown("- How much does the RoboSorter 3000 cost?")
    st.markdown("- How many vacation days do employees get?")
    st.markdown("- Who founded Acme Robotics?")
    st.markdown("- Do I need special flooring for the robot?")

# render chat history
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["user"])
    with st.chat_message("assistant"):
        st.markdown(turn["assistant"])
        if show_sources and turn.get("sources"):
            st.caption(f"Sources: {', '.join(set(turn['sources']))}")

user_input = st.chat_input("Ask a question about Acme Robotics...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, chunks, sources = ask(user_input, st.session_state.history)
        st.markdown(answer)
        if show_sources:
            st.caption(f"Sources: {', '.join(set(sources))}")
            with st.expander("Retrieved chunks used"):
                for i, c in enumerate(chunks):
                    st.markdown(f"**Chunk {i+1}** ({sources[i]}):\n\n{c}")

    st.session_state.history.append({"user": user_input, "assistant": answer, "sources": sources})
