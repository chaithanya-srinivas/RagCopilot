import streamlit as st
from pathlib import Path
import io, sys, builtins, re
import pandas as pd
import duckdb
import altair as alt

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(page_title="Private RAG Analyst — Multi-table + Charts + History", page_icon="🗂️", layout="wide")
st.title("🗂️ Private RAG Analyst — Multi-table (SQL/Pandas + Charts) with History")

# --- init history ---
if "history" not in st.session_state:
    st.session_state["history"] = []  # list of dicts: {q, raw, kind, body, result_preview}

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
    st.subheader("Settings")
    top_k = st.slider("Top-K passages", 1, 8, 3)
    if st.button("Rebuild index"):
        st.cache_resource.clear(); st.experimental_rerun()

    st.markdown("---")
    st.subheader("History")
    if st.session_state["history"]:
        for i, h in enumerate(reversed(st.session_state["history"])):
            idx = len(st.session_state["history"]) - 1 - i
            label = f"{idx+1}. {h['kind']} — {h['q'][:40]}{'...' if len(h['q'])>40 else ''}"
            if st.button(label, key=f"hist_btn_{idx}"):
                st.session_state["selected_history"] = idx
                st.experimental_rerun()
        if st.button("Clear history"):
            st.session_state["history"].clear()
            st.experimental_rerun()
    else:
        st.caption("No history yet.")

data_dir = Path("data")
csv_files = sorted([p for p in data_dir.glob("*.csv")])
table_names = [p.stem for p in csv_files]
st.markdown("**Detected tables:** " + (", ".join(f"`{t}`" for t in table_names) if table_names else "_none_"))

# use first CSV as df for Pandas mode
df = pd.read_csv(csv_files[0]) if csv_files else None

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

def extract_tool_code(text: str):
    if not text: return None, text
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*","",cleaned); cleaned = re.sub(r"\s*```$","",cleaned)
    m = re.search(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL|re.MULTILINE)
    if m: return m.group(1).upper(), m.group(2).strip()
    m_all = list(re.finditer(r"(?i)^\s*(SQL|PY)\s*:\s*(.*)$", cleaned, flags=re.DOTALL|re.MULTILINE))
    if m_all: return m_all[-1].group(1).upper(), m_all[-1].group(2).strip()
    if re.search(r"(?i)\bselect\b", cleaned): return "SQL", cleaned
    return None, cleaned

def register_all_csvs(con: duckdb.DuckDBPyConnection):
    for p in csv_files:
        tbl = p.stem
        con.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT * FROM read_csv_auto('{str(p)}')")

def try_plot(df: pd.DataFrame):
    if df is None or df.empty: return None
    if len(df.columns) >= 2:
        cat_col, val_col = df.columns[0], df.columns[1]
        if pd.api.types.is_numeric_dtype(df[val_col]):
            return alt.Chart(df).mark_bar().encode(x=alt.X(cat_col, sort='-y'), y=val_col).properties(width=600)
    return None

# ---------- Main UI ----------
st.markdown("Ask a question. The assistant will auto-choose SQL (multi-table) or Pandas and record each run in History.")
user_q = st.text_input("Question")

if st.button("Ask (Auto)"):
    retr = index.as_retriever(similarity_top_k=top_k).retrieve(user_q or "")
    ctx = "\n\n".join([n.text for n in retr])
    available = ", ".join(table_names) if table_names else "none"
    llm = Ollama(model="llama3.1", request_timeout=120)

    prompt = f"""
Available tables:
{available}
Schemas:
- sales: region, quarter, revenue
- customers: customer_id, region, segment

Rules:
- Reply ONLY with one block.
- Start with exactly 'SQL:' or 'PY:' on the first line.
- Do NOT add explanations, comments, markdown, or anything else.
- Do NOT wrap in ``` or use words like "However".
- If SQL: output a valid SELECT query over the tables.
- If PY: output pandas code using df (first CSV), ending with print(...).
Context:
{ctx}

Question:
{user_q}
"""
    with st.spinner("Choosing tool + drafting…"):
        raw = llm.complete(prompt).text.strip()

    st.markdown("### Raw model output")
    st.code(raw, language="text")

    kind, body = extract_tool_code(raw)
    result_preview = ""
    if kind == "SQL":
        try:
            con = duckdb.connect(); register_all_files(con)
            result = con.execute(body).fetchdf()
            st.success("Ran SQL via DuckDB")
            st.dataframe(result, use_container_width=True)
            chart = try_plot(result)
            if chart: st.altair_chart(chart, use_container_width=True)
            # save a short preview for history (head 5)
            result_preview = result.head(5).to_markdown(index=False)
        except Exception as e:
            st.error(f"SQL ERROR: {e}")
            st.code(body, language="sql")
            result_preview = f"SQL ERROR: {e}"
    elif kind == "PY":
        if df is None:
            st.error("No CSV found for Pandas.")
            result_preview = "No CSV found for Pandas."
        else:
            ok, out = run_in_sandbox(body, df)
            if ok:
                st.success("Ran Pandas code")
                st.code(out)
                result_preview = out.splitlines()[:12]
                result_preview = "\n".join(result_preview)
            else:
                st.error(out)
                result_preview = out
            st.code(body, language="python")
    else:
        st.warning("Could not detect SQL or PY block.")
        kind, body = "UNKNOWN", raw
        result_preview = "(no result)"

    # record history
    st.session_state["history"].append({
        "q": user_q,
        "raw": raw,
        "kind": kind,
        "body": body,
        "result_preview": result_preview
    })

# Selected history item viewer
sel = st.session_state.get("selected_history", None)
if sel is not None and 0 <= sel < len(st.session_state["history"]):
    h = st.session_state["history"][sel]
    st.markdown("---")
    st.subheader(f"History #{sel+1}")
    st.markdown(f"**Question:** {h['q']}")
    st.markdown(f"**Kind:** {h['kind']}")
    st.markdown("**Result preview:**")
    st.code(h["result_preview"] or "(empty)", language="text")
    st.markdown("**Proposed code/query:**")
    if h["kind"] == "SQL":
        st.code(h["body"], language="sql")
    elif h["kind"] == "PY":
        st.code(h["body"], language="python")
    else:
        st.code(h["body"], language="text")
