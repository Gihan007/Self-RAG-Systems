
# 🧠 Self-RAG System with LangChain & LangGraph

This project implements a **Self-RAG (Self-Refining Retrieval-Augmented Generation)** system using **LangChain**, **LangGraph**, **Groq LLMs**, and **Chroma VectorStore**.

Unlike standard RAG, **Self-RAG adds reasoning steps**:

* Grades retrieved documents for **relevance**
* Detects **hallucinations** in LLM outputs
* Evaluates if the **answer resolves the user’s question**
* If not useful, **rewrites the query** and retries retrieval

This creates a **self-correcting, loop-based agentic RAG pipeline**.

---

## 📌 Features

* ✅ **Retriever Tool** powered by Chroma + HuggingFace embeddings
* ✅ **Document Relevance Grader** (filters out irrelevant docs)
* ✅ **Query Rewriter** (rewrites unhelpful queries for better retrieval)
* ✅ **Hallucination Detection** (checks grounding in retrieved facts)
* ✅ **Answer Grader** (ensures answer actually resolves the question)
* ✅ **LangGraph Workflow** for iterative refinement and decision-making
* ✅ Visualization of workflow as **graph diagram**

---

## ⚙️ Tech Stack

* [LangChain](https://www.langchain.com/) – Framework for building LLM apps
* [LangGraph](https://www.langchain.com/langgraph) – State machine for agent workflows
* [Groq](https://groq.com/) – High-speed inference with `Gemma2-9b-It`
* [Chroma](https://www.trychroma.com/) – Vector database for retrieval
* [HuggingFace Embeddings](https://huggingface.co/) – `all-MiniLM-L6-v2` for embeddings
* [LangSmith](https://smith.langchain.com) – Tracing and observability

---

## 📂 Workflow

1. **Retrieve Docs** → from Lilian Weng’s blog (AI agents & prompt engineering)
2. **Grade Docs** → keep only relevant ones
3. **Generate Answer** → use RAG prompt + LLM
4. **Hallucination Check** → verify answer is grounded in facts
5. **Answer Grading** → verify if it resolves the question
6. **Query Rewriting (if needed)** → retry retrieval with improved query
7. **End** → return grounded + useful response

---

## 📊 Workflow Flowchart

```mermaid
flowchart TD
    START([Start]) --> A[Docs_Vector_Retrieve]
    A --> B[Grading_Generated_Documents]
    B -->|generate| C[Content_Generator]
    B -->|transform_query| D[Transform_User_Query]
    C -->|useful| END([End])
    C -->|not useful| D
    D -->|Retriever| A
    D -->|query_not_at_all_relevant| END
```

> This Mermaid flowchart illustrates the **iterative Self-RAG process**: retrieval → grading → generation → hallucination/answer check → query rewrite → loop back if needed.

---

## 🚀 Example Queries

```python
inputs = {"question": "Explain how the different types of agent memory work?"}
app.invoke(inputs)["generation"]

inputs = {"question": "Who is a prompt engineering?"}
app.invoke(inputs)["generation"]

inputs = {"question": "Who was the first president of Sri Lanka?"}
app.invoke(inputs)["generation"]
```

---

## 📦 Installation

```bash
git clone https://github.com/your-username/self-rag-system.git
cd self-rag-system
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_key
LANGCHAIN_API_KEY=your_langchain_key
GROQ_API_KEY=your_groq_key
```

---

## ▶️ Run

```bash
jupyter notebook self_rag.ipynb
```

Or run the workflow script directly:

```bash
python self_rag.py
```

---

## 📜 Requirements

```txt
langchain
langchain-core
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-groq
langgraph
chromadb
huggingface-hub
tiktoken
python-dotenv
```

---

## 🔮 Future Improvements

* Add more **retrievers** (Tavily, Google Search API)
* Multi-turn conversations with memory
* Evaluation benchmarks for **retrieval precision & grounding**



