import streamlit as st
from pathlib import Path
import io, sys, builtins, re
import pandas as pd
import duckdb
import altair as alt

# LlamaIndex + Chroma + Ollama
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(page_title="Private RAG Analyst — Hybrid", page_icon="🌀", layout="wide")
st.title("🌀 Private RAG Analyst — Structured (SQL/Pandas) + Unstructured (Docs)")

# ---------- Build/Load RAG index over ./data (works for both modes) ----------
@st.cache_resource
def get_index():
    client = chromadb.PersistentClient(path="./chroma_db", settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("rag_docs")
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Settings.llm = Ollama(model="llama3.1", request_timeout=120)
    docs = SimpleDirectoryReader("data").load_data()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(docs, storage_context=storage_context)

index = get_index()

with st.sidebar:
    st.subheader("Mode")
    mode = st.radio("Choose analysis mode", ["Structured (SQL/Pandas)", "Unstructured (Docs Q&A)"])
    st.subheader("Settings")
    top_k = st.slider("Top-K passages", 1, 8, 3)
    if st.button("Rebuild index"):
        st.cache_resource.clear(); st.experimental_rerun()

# ---------- Helpers shared with structured mode ----------
data_dir = Path("data")
csv_files = sorted([p for p in data_dir.glob("*.csv")])
parquet_files = sorted([p for p in data_dir.glob("*.parquet")])
table_files = csv_files + parquet_files
table_names = [p.stem for p in table_files]

def register_all_files(con: duckdb.DuckDBPyConnection):
    for fp in csv_files:
        con.execute(f"CREATE OR REPLACE TABLE {fp.stem} AS SELECT * FROM read_csv_auto('{str(fp)}')")
    for fp in parquet_files:
        con.execute(f"CREATE OR REPLACE TABLE {fp.stem} AS SELECT * FROM read_parquet('{str(fp)}')")

def extract_tool_code(text: str):
    if not text: return None, text
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*","",cleaned); cleaned = re.sub(r"\s*```$","",cleaned)
    m = re.search(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL|re.MULTILINE)
    if m: return m.group(1).upper(), m.group(2).strip()
    m_all = list(re.finditer(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL|re_MULTILINE))
    if m_all: return m_all[-1].group(1).upper(), m_all[-1].group(2).strip()
    if re.search(r"(?i)\bselect\b", cleaned): return "SQL", cleaned
    return None, cleaned

def try_plot(df: pd.DataFrame):
    if df is None or df.empty: return None
    if len(df.columns) >= 2:
        cat_col, val_col = df.columns[0], df.columns[1]
        if pd.api.types.is_numeric_dtype(df[val_col]):
            return alt.Chart(df).mark_bar().encode(x=alt.X(cat_col, sort='-y'), y=val_col).properties(width=640)
    return None

# ---------- Unstructured Mode ----------
if mode == "Unstructured (Docs Q&A)":
    st.markdown("**Docs in `./data` are indexed for semantic Q&A.** Ask natural questions; you’ll get grounded answers with citations.")
    user_q = st.text_input("Question about your documents (e.g., 'What drove Q2 revenue growth?')")
    if st.button("Ask (Docs Q&A)"):
        qe = index.as_query_engine(similarity_top_k=top_k)
        with st.spinner("Answering from retrieved context…"):
            resp = qe.query(user_q)
        st.markdown("### Answer")
        st.write(str(resp))
        st.markdown("### Sources")
        for i, sn in enumerate(resp.source_nodes, 1):
            meta = getattr(sn.node, "metadata", {}) or {}
            st.write(f"[{i}] {meta.get('file_name','unknown')}  (score={getattr(sn,'score',None)})")

# ---------- Structured Mode ----------
else:
    st.markdown("**Detected tables:** " + (", ".join(f"`{t}`" for t in table_names) if table_names else "_none_"))
    df = pd.read_csv(csv_files[0]) if csv_files else None

    # Minimal sandbox for Pandas (keeps you in control)
    def run_in_sandbox(code: str, df: pd.DataFrame):
        ALLOWED_BUILTINS = {
            "len": builtins.len, "range": builtins.range, "min": builtins.min, "max": builtins.max,
            "sum": builtins.sum, "abs": builtins.abs, "print": builtins.print, "sorted": builtins.sorted,
            "enumerate": builtins.enumerate, "zip": builtins.zip, "map": builtins.map, "round": builtins.round
        }
        SAFE_GLOBALS = {"__builtins__": ALLOWED_BUILTINS, "pd": pd, "df": df}
        buf = io.StringIO(); old = sys.stdout; sys.stdout = buf
        try: exec(code, SAFE_GLOBALS, {})
        except Exception as e:
            sys.stdout = old; return False, f"ERROR: {e}"
        finally:
            if sys.stdout is not old: sys.stdout = old
        return True, buf.getvalue().strip() or "(no output)"

    user_q = st.text_input("Structured question (e.g., 'Average revenue by region', 'Rows per segment', 'Join customers and sales')")
    if st.button("Ask (Auto SQL/Pandas)"):
        retr = index.as_retriever(similarity_top_k=top_k).retrieve(user_q or "")
        ctx = "\n\n".join([n.text for n in retr])
        available = ", ".join(table_names) if table_names else "none"
        llm = Ollama(model="llama3.1", request_timeout=120)
        prompt = f"""
Available tables: {available}

Rules:
- Output only one block.
- First line must be exactly 'SQL:' or 'PY:'.
- No comments, no markdown, no explanations, no backticks.
- If SQL: output a valid SELECT over available tables.
- If PY: output pandas code using df (preloaded from first CSV), ending with print(...).

Context:
{ctx}

Question:
{user_q}
""".strip()

        with st.spinner("Choosing tool + drafting…"):
            raw = llm.complete(prompt).text.strip()

        st.markdown("### Raw model output")
        st.code(raw, language="text")

        kind, body = extract_tool_code(raw)
        if kind == "SQL":
            try:
                con = duckdb.connect(); register_all_files(con)
                result = con.execute(body).fetchdf()
                st.success("Ran SQL via DuckDB")
                st.dataframe(result, use_container_width=True)
                chart = try_plot(result)
                if chart: st.altair_chart(chart, use_container_width=True)
            except Exception as e:
                st.error(f"SQL ERROR: {e}")
                st.code(body, language="sql")
        elif kind == "PY":
            if df is None:
                st.error("No CSV found for Pandas.")
            else:
                ok, out = run_in_sandbox(body, df)
                if ok:
                    st.success("Ran Pandas code")
                    st.code(out)
                else:
                    st.error(out)
                st.code(body, language="python")
        else:
            st.warning("Could not detect SQL or PY block. Try rephrasing.")
