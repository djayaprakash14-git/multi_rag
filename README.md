# Multi-PDF RAG App with Sources

Week 2 · Day 4 assignment. A Streamlit + LangChain app that indexes several PDFs into one FAISS store and answers questions with the file name and page number of every source.

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-key" # Windows PowerShell: $env:OPENAI_API_KEY="your-key"
streamlit run rag_app.py
```

## How it works

1. Upload several PDFs at once.
2. Each PDF is loaded page by page (`PyPDFLoader`), split into ~1000-character chunks, and all chunks go into one FAISS vector store kept in `st.session_state`.
3. A question retrieves the top 4 matching chunks across all files.
4. The model answers only from those chunks, cites `[file p.X]`, and states it plainly when two files disagree.
5. Sources (file + page) are listed under every answer.
