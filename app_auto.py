# app_auto.py
import streamlit as st
from pathlib import Path
import io, sys, builtins, re
import pandas as pd
import duckdb

# --- LlamaIndex + Chroma + Ollama ---
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(page_title="Private RAG Analyst — Auto (SQL or Pandas)", page_icon="🧠", layout="wide")
st.title("🧠 Private RAG Analyst — Auto choose SQL or Pandas")

# -------------------- Index --------------------
@st.cache_resource
def get_index():
    client = chromadb.PersistentClient(
        path="./chroma_db",
        settings=ChromaSettings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection("rag_docs")

    # local embeddings + local LLM
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Settings.llm = Ollama(model="llama3.1", request_timeout=120)

    docs = SimpleDirectoryReader("data").load_data()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
    return index

index = get_index()

with st.sidebar:
    st.subheader("Settings")
    top_k = st.slider("Top-K passages", 1, 8, 3)
    if st.button("Rebuild index"):
        st.cache_resource.clear()
        st.experimental_rerun()

# prepare demo CSV as a table named 'sales' if present
csv_path = Path("data/sales.csv")
df = pd.read_csv(csv_path) if csv_path.exists() else None

# -------------------- Sandbox for Pandas --------------------
def run_in_sandbox(code: str, df: pd.DataFrame):
    """Minimal sandbox for tiny EDA snippets. No imports / files / network."""
    ALLOWED_BUILTINS = {
        "len": builtins.len, "range": builtins.range,
        "min": builtins.min, "max": builtins.max, "sum": builtins.sum,
        "abs": builtins.abs, "print": builtins.print, "sorted": builtins.sorted,
        "enumerate": builtins.enumerate, "zip": builtins.zip, "map": builtins.map,
        "round": builtins.round
    }
    SAFE_GLOBALS = {"__builtins__": ALLOWED_BUILTINS, "pd": pd, "df": df}
    buf = io.StringIO(); old_stdout = sys.stdout; sys.stdout = buf
    try:
        exec(code, SAFE_GLOBALS, {})
    except Exception as e:
        sys.stdout = old_stdout
        return False, f"ERROR: {e}"
    finally:
        if sys.stdout is not old_stdout:
            sys.stdout = old_stdout
    return True, buf.getvalue().strip() or "(no output)"

# -------------------- Robust parser --------------------
def extract_tool_code(text: str):
    """
    Normalize model output and extract a single SQL or PY block.
    Accepts slight deviations (backticks, explanations) and tries to recover.
    Returns tuple: ("SQL", sql_string) or ("PY", python_code) or (None, raw_text)
    """
    if not text:
        return None, text

    # strip code fences and markdown
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # find first explicit prefix
    m = re.search(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL | re.MULTILINE)
    if m:
        kind = m.group(1).upper()
        body = m.group(2).strip()
        return kind, body

    # if the model added analysis first, grab the last prefixed block
    m_all = list(re.finditer(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL | re.MULTILINE))
    if m_all:
        kind = m_all[-1].group(1).upper()
        body = m_all[-1].group(2).strip()
        return kind, body

    # last resort: try to detect a SELECT as SQL
    if re.search(r"(?i)\bselect\b", cleaned):
        return "SQL", cleaned

    return None, cleaned

# -------------------- UI --------------------
st.markdown("Ask a question. The assistant will **choose SQL or Pandas** automatically and show the plan + results.")
user_q = st.text_input("Question (e.g., 'Average revenue by region', 'Total revenue in Q2 for Southeast', 'Rows per region')")

if st.button("Ask (Auto)"):
    # Retrieve small context to guide the model (schema notes + docs)
    retr = index.as_retriever(similarity_top_k=top_k).retrieve(user_q or "")
    ctx = "\n\n".join([n.text for n in retr])

    llm = Ollama(model="llama3.1", request_timeout=120)

    prompt = f"""
You are a careful local data assistant.

Choose the best tool for the user question:
- Use SQL when the task is aggregations/filters/joins that map cleanly to SQL over a single table named 'sales'.
- Use Pandas when the task needs custom Python logic.

You MUST follow these output rules EXACTLY:
- Answer with **one block only**.
- Do NOT add explanations, comments, or markdown.
- Do NOT use triple backticks.
- Reply in plain text **starting with either `SQL:` or `PY:`** followed by the content.

If SQL is best, reply ONLY:
SQL:
<one SELECT query against table 'sales'>

If Pandas is best, reply ONLY:
PY:
<python code that operates on a preloaded pandas DataFrame named df; do not import modules; do not read/write files; end with print(...)>

Context (docs + schema hints, may include column names, example values, or notes):
{ctx}

User question:
{user_q}
""".strip()

    with st.spinner("Choosing tool + drafting…"):
        raw = llm.complete(prompt).text.strip()

    st.markdown("### Raw model output (for debugging)")
    st.code(raw, language="text")

    kind, body = extract_tool_code(raw)
    if kind is None:
        st.warning("Could not detect a clean SQL or PY block. Try rephrasing your question.")
    elif kind == "SQL":
        try:
            con = duckdb.connect()
            if csv_path.exists():
                # always (re)register the CSV as 'sales'
                con.execute("CREATE OR REPLACE TABLE sales AS SELECT * FROM read_csv_auto('data/sales.csv')")
            result = con.execute(body).fetchdf()
            st.success("Ran SQL via DuckDB")
            st.dataframe(result, use_container_width=True)
        except Exception as e:
            st.error(f"SQL ERROR: {e}")
            st.code(body, language="sql")
    elif kind == "PY":
        if df is None:
            st.error("No 'data/sales.csv' found to create df.")
        else:
            ok, out = run_in_sandbox(body, df)
            if ok:
                st.success("Ran Pandas code in sandbox")
                st.code(out)
            else:
                st.error(out)
            st.markdown("#### Executed code")
            st.code(body, language="python")