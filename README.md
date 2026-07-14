# Simple RAG Chatbot (Gemini + ChromaDB)

A minimal, functional Retrieval-Augmented Generation chatbot built with the
Gemini API and a local ChromaDB vector store. Sample data about a fictional
company, "Acme Robotics," is included so you can test the pipeline
immediately, then swap in your own text files later.

## Project Structure
```
rag_chatbot/
├── data/
│   ├── company_info.txt
│   ├── product_faq.txt
│   └── employee_handbook.txt
├── ingest.py          # loads, chunks, embeds, and stores docs
├── chatbot.py          # CLI retrieval + generation + chat loop
├── app.py              # Streamlit web front end
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. Create and activate a virtual environment:
   ```
   python -m venv ragenv
   source ragenv/bin/activate   # Windows: ragenv\Scripts\activate
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your real Gemini API key:
   ```
   cp .env.example .env
   ```
   Then edit `.env` so it contains:
   ```
   GOOGLE_API_KEY=your_actual_key_here
   ```

## Usage

Step 1 — Ingest the sample data into the vector database (run once, and again
whenever you edit files in `data/`):
```
python ingest.py
```

Step 2 — Start chatting via CLI:
```
python chatbot.py
```

Step 2b — Or start the web front end (Streamlit):
```
streamlit run app.py
```
This opens a browser chat UI at http://localhost:8501 with a sidebar toggle to inspect retrieved chunks and a reset button.

Example questions to try against the included sample data:
- "How much does the RoboSorter 3000 cost?"
- "How many vacation days do employees get?"
- "Who founded Acme Robotics?"
- "Do I need special flooring for the robot?"

Type `reset` to clear conversation memory, or `exit` to quit.

## How It Works

1. `ingest.py` reads every `.txt` file in `data/`, splits it into overlapping
   chunks (~500 characters), and calls Gemini's `text-embedding-004` model to
   convert each chunk into a vector.
2. Vectors are stored locally in ChromaDB (`chroma_db/` folder), so no external
   database server is needed.
3. `chatbot.py` embeds your question the same way, retrieves the top 3 most
   similar chunks via cosine similarity, and inserts them into a prompt sent to
   `gemini-2.0-flash`.
4. Gemini answers strictly from the retrieved context, and the chatbot prints
   both the answer and which source file(s) it drew from.

## Customizing With Your Own Data

Replace the files in `data/` with your own `.txt` files (notes, docs, articles),
then re-run `python ingest.py` to rebuild the vector database. No other code
changes are required. For PDFs or Word docs, add a text-extraction step (e.g.
`pypdf` or `python-docx`) before chunking.

## Next Steps to Extend This

- Add PDF/DOCX loaders for real documents.
- Swap the CLI loop for a Flask or Streamlit web UI.
- Add a "show retrieved chunks" debug mode to see exactly what context Gemini used.
- Experiment with chunk size and top_k to see how retrieval quality changes.
