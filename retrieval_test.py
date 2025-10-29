from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb

# 1) Use a small, CPU-friendly embedding model (runs locally)
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2) Load docs from ./data
docs = SimpleDirectoryReader(input_dir="data").load_data()
print(f"Loaded {len(docs)} documents")
# 3) Create / connect to a local Chroma store
client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = client.get_or_create_collection("rag_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 4) Build (or rebuild) the index
index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
print("Index built ✅")

# 5) Quick retrieval test (no LLM): show top 3 chunks & scores
retriever = index.as_retriever(similarity_top_k=3)
query = "What drove Q2 revenue growth?"
nodes = retriever.retrieve(query)

print("\nQUERY:", query)
for i, n in enumerate(nodes, 1):
    # some node objects store score in n.score, others in metadata; guard accordingly
    score = getattr(n, "score", None)
    print(f"\n#{i}  score={score}")
    print("SOURCE:", n.node.metadata.get("file_name"))
    print("TEXT:\n", n.text)
