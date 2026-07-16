from rag.vector_store import LocalVectorStore


if __name__ == "__main__":
    store = LocalVectorStore()
    store.build()
    print(f"Built vector index with {len(store.texts)} chunks.")
