"""
Week 2 · Day 4 — Multi-PDF RAG App with Sources
Run with:  streamlit run rag_app.py
Needs:     OPENAI_API_KEY set as an environment variable
"""

import os
import tempfile

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------- Settings ----------
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # overlap so sentences aren't cut in half
TOP_K = 4              # how many chunks to retrieve per question
MODEL = "gpt-4o-mini"

st.set_page_config(page_title="Multi-PDF RAG", page_icon="📚")
st.title("📚 Ask questions across your PDFs")

# ---------- API key from environment ----------
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY='your-key'")
    st.stop()


# ---------- Step 2: index every upload into one store ----------
def build_store(files):
    """Load every PDF, split into chunks, and put them all in ONE FAISS store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    for f in files:
        # PyPDFLoader needs a real file path, so save the upload to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.getvalue())
            tmp_path = tmp.name

        pages = PyPDFLoader(tmp_path).load()   # one Document per page
        os.remove(tmp_path)

        for p in pages:
            # Replace the temp path with the real file name,
            # and make page numbers human-friendly (PyPDF counts from 0)
            p.metadata["source"] = f.name
            p.metadata["page"] = p.metadata.get("page", 0) + 1

        # The splitter copies metadata onto every chunk, so file + page survive
        chunks.extend(splitter.split_documents(pages))

    store = FAISS.from_documents(chunks, OpenAIEmbeddings())
    return store, len(chunks)


files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files:
    # Rebuild only when the set of uploaded files changes
    file_key = tuple(sorted(f.name for f in files))
    if st.session_state.get("file_key") != file_key:
        with st.spinner(f"Indexing {len(files)} file(s)..."):
            store, n_chunks = build_store(files)
        st.session_state.store = store
        st.session_state.n_chunks = n_chunks
        st.session_state.file_key = file_key

    st.write("**Uploaded:** " + ", ".join(st.session_state.file_key))
    st.success(f"Indexed {st.session_state.n_chunks} chunks")


# ---------- Step 3: answer with sources ----------
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the context below. Each excerpt is labelled "
     "with its file name and page.\n"
     "Rules:\n"
     "1. Cite the label in square brackets after each fact, e.g. [handbook.pdf p.7].\n"
     "2. If different files DISAGREE, do not pick one silently. Say so clearly, "
     "e.g. 'The sources disagree: handbook.pdf p.7 says X, while policy.pdf p.2 says Y.'\n"
     "3. If the answer is not in the context, say \"I couldn't find that in the documents.\"\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


if "store" in st.session_state:
    question = st.text_input("Ask a question about your documents")

    if question:
        retriever = st.session_state.store.as_retriever(search_kwargs={"k": TOP_K})
        docs = retriever.invoke(question)

        llm = ChatOpenAI(model=MODEL, temperature=0)
        chain = PROMPT | llm
        with st.spinner("Thinking..."):
            answer = chain.invoke(
                {"context": format_docs(docs), "question": question}
            ).content

        st.markdown(f"**A:** {answer}")

        # Unique sources, in the order they were retrieved
        sources = list(dict.fromkeys(
            f"{d.metadata['source']} - page {d.metadata['page']}" for d in docs
        ))
        st.caption("Sources: " + " | ".join(sources))

        # Chunk-size check from the assignment: too many pages = chunks too small
        if len(sources) >= 4:
            st.info(
                f"This answer pulled from {len(sources)} different pages. "
                "If answers feel scattered, try a larger CHUNK_SIZE."
            )

        with st.expander("See the retrieved chunks"):
            for d in docs:
                st.markdown(f"**{d.metadata['source']} — page {d.metadata['page']}**")
                st.text(d.page_content[:500] + ("..." if len(d.page_content) > 500 else ""))
else:
    st.info("Upload one or more PDFs to get started.")
