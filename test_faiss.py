import numpy as np
from src.vectorstore import FaissVectorStore

# Create store in a temp folder
store = FaissVectorStore(persist_dir="faiss_store_test", embedding_model="all-MiniLM-L6-v2")

# Add a few fake "documents"
texts = [
    "Apple is a fruit.",
    "Flutter is used to build mobile apps.",
    "FAISS is a library for similarity search."
]
embeddings = store.model.encode(texts).astype("float32")
metas = [{"text": t} for t in texts]

store.add_embeddings(np.array(embeddings), metas)
store.save()

# Query
results = store.query("What is Flutter?", top_k=2)
print(results)
