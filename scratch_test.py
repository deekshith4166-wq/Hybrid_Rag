from rag_engine import HybridRAGEngine

engine = HybridRAGEngine()

print("Processing PDF...")
engine.process_pdf("animals_guide.pdf")

questions = [
    "What is this document about?",
    "What is JavaScript?"
]

for q in questions:
    print(f"\nQuestion: {q}")

    docs = engine.retriever.invoke(q)

    if not engine.is_relevant(q, docs):
        print("❌ Not relevant to document")
        continue

    print("✅ Relevant query")

    print("\nRetrieved Context:")
    for i, doc in enumerate(docs):
        print(f"--- Doc {i+1} ---")
        print(doc.page_content)

    print("\nLLM Answer:")
    print(engine.query(q))