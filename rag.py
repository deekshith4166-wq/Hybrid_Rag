import os
from rag_engine import HybridRAGEngine


def main():
    print("=== Hybrid RAG CLI (Polite Mode) ===")

    engine = HybridRAGEngine()

    while True:
        pdf_path = input("\nEnter PDF path: ").strip().strip('"').strip("'")

        if os.path.exists(pdf_path) and pdf_path.lower().endswith(".pdf"):
            break
        else:
            print("❌ Invalid file. Try again.")

    print(f"\n📄 Processing: {os.path.basename(pdf_path)}")

    try:
        engine.process_pdf(pdf_path)
        print("✅ Ready! Ask questions.")
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    while True:
        query = input("\n💬 Ask (or 'exit'): ").strip()

        if query.lower() == "exit":
            print("👋 Bye!")
            break

        if not query:
            continue

        print("\n🤖 Thinking...")
        answer = engine.query(query)

        print("\n📌 Answer:", answer)


if __name__ == "__main__":
    main()