from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama

import chromadb
from chromadb.config import Settings as ChromaSettings

# 0) Privacy: turn off Chroma telemetry
chroma_client = chromadb.PersistentClient(
    path="./chroma_db",
    settings=ChromaSettings(anonymized_telemetry=False)
)

# 1) Local embedding model (CPU-friendly; fine for small corpora)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2) Local LLM via Ollama
Settings.llm = Ollama(model="llama3.1", request_timeout=120)

# 3) Load docs & (re)build index (uses Chroma to persist vectors)
docs = SimpleDirectoryReader(input_dir="data").load_data()
collection = chroma_client.get_or_create_collection("rag_docs")
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)

# 4) Ask a question with retrieval + LLM synthesis
query_engine = index.as_query_engine(similarity_top_k=3)
question = "What drove Q2 revenue growth?"
response = query_engine.query(question)

print("\nQ:", question)
print("\nA:", str(response))

# 5) Show citations/sources
print("\nSources:")
for i, sn in enumerate(response.source_nodes, 1):
    meta = getattr(sn.node, "metadata", {}) or {}
    print(f"  [{i}] {meta.get('file_name', 'unknown')}  (score={getattr(sn, 'score', None)})")
