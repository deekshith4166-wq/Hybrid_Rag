import os
import shutil
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever
from langchain_core.prompts import PromptTemplate


class HybridRAGEngine:
    def __init__(self, model_name="llama3.2:1b"):
        self.model_name = model_name
        self.processed_file = None
        self.retriever = None

        # ✅ Embedding model
        self.embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # ✅ LLM
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=0.1
        )

        # ✅ FINAL BALANCED PROMPT
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are an intelligent document-based assistant.

Your job is to provide clear, detailed, and well-explained answers using ONLY the given context.

--------------------------------
BEHAVIOR RULES:
--------------------------------
1. If the user asks a QUESTION:
   → Give a clear, well-structured explanation.
   → Do NOT give short or one-line answers.
   → Explain in 3–6 sentences minimum.

2. If the user gives a TOPIC (not a question):
   → Treat it as "Explain this topic".
   → Provide a detailed explanation in simple words.

3. If the answer is PARTIALLY available:
   → Answer with available information and explain it properly.

4. If the answer is NOT present in the context:
   → Respond EXACTLY with:
   "I'm sorry, I couldn't find this information in the document."

5. Do NOT use outside knowledge.
6. Do NOT hallucinate.

--------------------------------
STYLE RULES:
--------------------------------
- Always explain in a natural, human-friendly way
- Avoid one-line answers
- Avoid raw bullet dumping unless necessary
- Make the answer easy to understand

--------------------------------
CONTEXT:
--------------------------------
{context}

--------------------------------
USER INPUT:
--------------------------------
{question}

--------------------------------
ANSWER:
--------------------------------
"""
)

    def process_pdf(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"PDF not found: {filepath}")

        loader = PyPDFLoader(filepath)
        documents = loader.load()

        if not documents:
            raise ValueError("PDF is empty or unreadable")

        # ✅ Better chunking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=150
        )
        docs = splitter.split_documents(documents)

        if not docs:
            raise ValueError("No chunks generated")

        persist_dir = f"./chromadb_{abs(hash(filepath))}"

        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)

        vectordb = Chroma.from_documents(
            docs,
            embedding=self.embedding,
            persist_directory=persist_dir
        )

        # ✅ Vector retriever
        vector_retriever = vectordb.as_retriever(
            search_kwargs={"k": 5}
        )

        # ✅ BM25 retriever
        bm25 = BM25Retriever.from_documents(docs)
        bm25.k = 5

        # ✅ Hybrid retriever
        self.retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25],
            weights=[0.5, 0.5]
        )

        self.processed_file = os.path.basename(filepath)

    # ✅ IMPROVED RELEVANCE CHECK
    def is_relevant(self, question, docs, threshold=0.25):
        try:
            q_emb = np.array(self.embedding.embed_query(question))

            scores = []
            for doc in docs:
                d_emb = np.array(
                    self.embedding.embed_documents([doc.page_content[:500]])[0]
                )

                sim = np.dot(q_emb, d_emb) / (
                    np.linalg.norm(q_emb) * np.linalg.norm(d_emb)
                )
                scores.append(sim)

            max_score = max(scores) if scores else 0
            print(f"[DEBUG] similarity: {max_score}")

            return max_score >= threshold

        except Exception as e:
            print(f"[ERROR] relevance check failed: {e}")
            return True  # fallback

    def query(self, question):
        if not self.retriever:
            return "Please upload and process a document first."

        try:
            docs = self.retriever.invoke(question)

            if not docs:
                return "I'm sorry, I couldn't find this information in the document."

            # ✅ STRICT BUT FAIR FILTER
            if not self.is_relevant(question, docs, threshold=0.25):
                return "I'm sorry, I couldn't find this information in the document."

            # ✅ Build context
            context = "\n\n".join([
                doc.page_content for doc in docs
            ])

            final_prompt = self.prompt.format(
                context=context,
                question=question
            )

            response = self.llm.invoke(final_prompt)
            answer = response.content.strip()

            # ✅ Safety fallback
            if not answer or len(answer) < 5:
                return "I'm sorry, I couldn't find this information in the document."

            return answer

        except Exception as e:
            return f"Error: {str(e)}"