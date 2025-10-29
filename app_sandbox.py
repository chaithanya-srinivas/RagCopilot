import streamlit as st
from pathlib import Path
import io, sys, builtins
import pandas as pd

# --- LlamaIndex + Chroma + Ollama ---
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(page_title="Private RAG Analyst (Sandboxed)", page_icon="🧪", layout="wide")
st.title("🧪 Private RAG Analyst — RAG + Sandboxed Python")

# --------- Helpers ---------
@st.cache_resource
def get_index():
    client = chromadb.PersistentClient(path="./chroma_db", settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("rag_docs")

    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Settings.llm = Ollama(model="llama3.1", request_timeout=120)

    docs = SimpleDirectoryReader("data").load_data()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
    return index

def run_in_sandbox(code: str, df: pd.DataFrame):
    """
    Super-minimal sandbox: restrict builtins, pre-inject pd and df.
    No network, no os, no file writes. Intended for small EDA snippets only.
    """
    ALLOWED_BUILTINS = {
        "len": builtins.len, "range": builtins.range,
        "min": builtins.min, "max": builtins.max, "sum": builtins.sum,
        "abs": builtins.abs, "print": builtins.print, "sorted": builtins.sorted,
        "enumerate": builtins.enumerate, "zip": builtins.zip, "map": builtins.map,
        "round": builtins.round
    }
    SAFE_GLOBALS = {"__builtins__": ALLOWED_BUILTINS, "pd": pd, "df": df}
    # capture stdout
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        exec(code, SAFE_GLOBALS, {})
    except Exception as e:
        sys.stdout = old_stdout
        return False, f"ERROR: {e}"
    finally:
        if sys.stdout is not old_stdout:
            sys.stdout = old_stdout
    return True, buf.getvalue().strip() or "(no output)"

index = get_index()

with st.sidebar:
    st.subheader("Settings")
    top_k = st.slider("Top-K passages", 1, 8, 3)
    if st.button("Rebuild index"):
        st.cache_resource.clear()
        st.experimental_rerun()

# Load a demo dataframe (later: allow choosing files)
csv_path = Path("data/sales.csv")
df = None
if csv_path.exists():
    df = pd.read_csv(csv_path)

# --------------- Chat / RAG ---------------
user_q = st.text_input("Ask a question about the docs/CSV (e.g., 'What drove Q2 revenue growth?' or 'Rows per region?')")

cols = st.columns([2,1])
with cols[0]:
    if st.button("Ask with RAG"):
        qe = index.as_query_engine(similarity_top_k=top_k)
        with st.spinner("Thinking locally…"):
            resp = qe.query(user_q)
        st.markdown("### Answer")
        st.write(str(resp))
        st.markdown("### Sources")
        for i, sn in enumerate(resp.source_nodes, 1):
            meta = getattr(sn.node, "metadata", {}) or {}
            st.write(f"[{i}] {meta.get('file_name','unknown')}  (score={getattr(sn,'score',None)})")

with cols[1]:
    gen = st.button("Generate pandas code")

# --------------- Code generation ---------------
if gen:
    # Build a tiny context string from top retrievals to guide code
    retr = index.as_retriever(similarity_top_k=top_k).retrieve(user_q or "")
    ctx = "\n\n".join([n.text for n in retr])
    llm = Ollama(model="llama3.1", request_timeout=120)

    # Prompt: only Python code, df already loaded
    prompt = f"""
You are a careful Python data assistant.
Context (docs and schema hints):
{ctx}

User question: {user_q}

Return ONLY executable Python code (no markdown). Follow these rules:
- Use the preloaded pandas DataFrame named df (already loaded from 'data/sales.csv' if it exists).
- Do NOT read or write any files, do NOT import modules, do NOT access network.
- Keep it small and deterministic.
- At the end, use print(...) to show the result (e.g., print(result.to_string(index=False))).

Example pattern:
result = df.groupby('region').size().reset_index(name='rows')
print(result.to_string(index=False))
"""
    with st.spinner("Drafting code…"):
        code = llm.complete(prompt).text.strip()
    st.session_state["proposed_code"] = code

# Show / edit proposed code
code_default = st.session_state.get("proposed_code", "print('Write a question then click Generate pandas code')")
st.markdown("### Proposed code")
code_box = st.text_area("Review & edit before running (uses df)", value=code_default, height=220)

# --------------- Run in sandbox ---------------
if st.button("Run code in sandbox"):
    if df is None:
        st.error("No 'data/sales.csv' found to create df. Add a CSV or adjust the app to select another file.")
    else:
        ok, out = run_in_sandbox(code_box, df)
        if ok:
            st.success("Sandbox run completed")
            st.code(out)
        else:
            st.error(out)
