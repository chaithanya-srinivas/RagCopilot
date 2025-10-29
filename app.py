import streamlit as st
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(page_title="Private RAG Analyst", page_icon="🔒", layout="wide")
st.title("🔒 Private RAG Analyst")

@st.cache_resource
def get_index():
    # Turn off Chroma telemetry; use a persistent folder
    client = chromadb.PersistentClient(path="./chroma_db", settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("rag_docs")

    # Local embeddings + local LLM
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Settings.llm = Ollama(model="llama3.1", request_timeout=120)

    # Build/refresh index from ./data
    docs = SimpleDirectoryReader("data").load_data()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
    return index

index = get_index()
query_engine = index.as_query_engine(similarity_top_k=3)

with st.sidebar:
    st.subheader("Settings")
    top_k = st.slider("Top-K passages", 1, 8, 3)
    if st.button("Rebuild index"):
        st.cache_resource.clear()
        st.experimental_rerun()

user_q = st.text_input("Ask a question about the docs in ./data")
if st.button("Ask") and user_q.strip():
    qe = index.as_query_engine(similarity_top_k=top_k)
    with st.spinner("Thinking locally…"):
        resp = qe.query(user_q)

    st.markdown("### Answer")
    st.write(str(resp))

    st.markdown("### Sources")
    for i, sn in enumerate(resp.source_nodes, 1):
        meta = getattr(sn.node, "metadata", {}) or {}
        st.write(f"[{i}] {meta.get('file_name','unknown')}  (score={getattr(sn,'score',None)})")
