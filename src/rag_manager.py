from src.vectorstore import FaissVectorStore

class RagManager:
    def __init__(self):
        self.stores = {
            "therapy": FaissVectorStore(
                persist_dir="projects/therapy/faiss_store",
                embedding_model="all-MiniLM-L6-v2"
            ),
            "parent": FaissVectorStore(
                persist_dir="projects/parent/faiss_store",
                embedding_model="all-MiniLM-L6-v2"
            ),
        }

    def init_demo_data(self):
        # Demo content so we can test both paths
        therapy_texts = [
            "Sinhala letter practice: words containing ට include ටික, ටටා, ටිකක්.",
            "Pronunciation practice should start with short simple words."
        ]
        parent_texts = [
            "My friend likes programming in Flutter.",
            "We discuss backend APIs and FastAPI."
        ]

        self._build_store("therapy", therapy_texts)
        self._build_store("parent", parent_texts)

    def _build_store(self, rag_id: str, texts: list[str]):
        store = self.stores[rag_id]
        embeddings = store.model.encode(texts).astype("float32")
        metas = [{"text": t} for t in texts]
        store.add_embeddings(embeddings, metas)
        store.save()

    def query(self, rag_id: str, query: str, top_k: int = 3):
        store = self.stores[rag_id]
        # load if already exists

        if not store.is_initialized():
            store.load()

        return store.query(query, top_k=top_k)

