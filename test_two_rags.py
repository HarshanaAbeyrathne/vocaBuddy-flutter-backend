from src.rag_manager import RagManager

rm = RagManager()
rm.init_demo_data()

print("\n--- THERAPY QUERY ---")
print(rm.query("therapy", "Give words with letter ට", top_k=2))

print("\n--- FRIEND QUERY ---")
print(rm.query("parent", "What does my friend like?", top_k=2))
