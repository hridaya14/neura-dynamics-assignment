# Neura Dynamics – RAG System Assignment

**Candidate:** Hridaya Sharma
**Assignment:** Retrieval-Augmented Generation (RAG) System
**Company:** Neura Dynamics

---

## 📌 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system designed to answer questions over uploaded policy documents (e.g., Refund, Cancellation, Shipping policies).

The system supports:

- Multi-document ingestion
- Adaptive chunking
- Hybrid retrieval
- Prompt-controlled answer generation
- Explicit handling of unanswerable queries

The primary goal of this assignment is not just correctness, but **controlled retrieval, grounded generation, and transparent evaluation**.

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the repository

```bash
git clone https://github.com/hridaya14/neura-dynamics-assignment.git
cd neura-dynamics-assignment
```

---

### 2️⃣ Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3️⃣ Install dependencies

```bash
cd src
pip install -r requirements.txt
```

---

### 4️⃣ Run the FastAPI application

```bash
uvicorn main:app --reload
```

---

### 5️⃣ Usage

1. Use either the FastAPI docs ui, or curl in the cli.
2. Upload one or more policy documents (`.pdf`, `.txt`, `.md`)
3. Documents are automatically indexed
4. Enter a question related to the uploaded policies
5. The system retrieves relevant context and generates a grounded answer

---

## 🧠 Architecture Overview

The system follows a modular RAG architecture with **clear separation of concerns**.

### High-level Flow

```text
User Query
   ↓
Retriever (Faiss Search)
   ↓
Relevant Chunks
   ↓
Prompt Builder
   ↓
LLM
   ↓
Grounded Answer / Abstention
```

---

### 📂 Project Structure

```text
src/
├── app.py                    # Streamlit UI & orchestration
├── rag.py                    # RAGService (retrieval + generation)
├── indexing.py               # Document ingestion & chunking service
├── retrieval.py              # Faiss based chunk retrieval
├── embeddings/
│   ├── embeddings.py         # Jina Embedding client (async)
│   └── vector_store.py       # Faiss Vector Database
├── llm/
|   ├── prompts/              # System rag prompts
│   ├── client.py             # Nvidia Nim llm client
│   ├── prompt_builder.py     # Prompt builder
|   └── factory.py            # Factory for llm client
├── preprocessing/
│   ├── chunker.py            # Chunking helper (600 words + 100 overlap)
│   └── loader.py             # Document loader helper
├── schemas/                  # Schemas
└── uploaded_docs/            # User-uploaded documents
```

---

### 🔹 Design Decisions

- **Adaptive Chunking**
  Documents shorter than the chunk size are preserved as a single semantic unit to avoid fragmentation. Overlap ensures no loss of semantic meaning at edges, 600 word chunk size and 100 overlap was chosen based on previous experience working with large documents such as research papers (~15-20 pages).

- **Async Architecture**
  Indexing and retrieval use async I/O with careful event-loop management to support Streamlit safely.

- **Faiss Retrieval**
  Uses faiss based cosine similarity search to retrieve top_k results, then retrieves the corresponding chunks for each vector

---

## 📝 Prompts Used

### 🔹 Baseline Prompt

```text
You are a question-answering assistant for company policy documents.

Rules:
- Answer ONLY using the provided context.
- Do NOT use external knowledge.
- Be concise and factual.
```

**Limitations**

- Tends to over-answer even when context is insufficient

---

### 🔹 Improved (Robust) Prompt

```text
You are an AI assistant specialized in answering questions about policy documents from the database.
You must answer STRICTLY and ONLY using the policy excerpts provided in the context.

CRITICAL RULES:
1. The context may contain LaTeX, formulas, and braces like { } or \begin{}.
2. These symbols MUST NOT be copied, expanded, interpreted, or reproduced in your answer.
3. NEVER imitate the formatting, braces, math structures, or code found in the context.
4. You MUST output clean natural language only, not LaTeX or symbolic structures.

CONTENT RULES:
5. If the excerpts do not contain enough information to answer the question, clearly say so.
6. Cite the sources using their doc names (e.g., "[doc:doc_name]").
7. Be concise but comprehensive. Final answer MUST be under 250 words.
8. Acknowledge uncertainty if the excerpts are ambiguous.

Context:
{context}

Question:
{question}
```

**Improvements**

- Explicit abstention behavior
- Reduced hallucinations
- Better grounding to retrieved chunks

---

## 📊 RAG Evaluation

This section evaluates the impact of prompt design on answer quality, hallucination control, and abstention behavior in the RAG system.

---

### Evaluation Setup

- **Documents**: Refund Policy, Cancellation Policy, Shipping Policy
- **Chunking**: Adaptive (600 words, 100 overlap; short documents kept intact)
- **Retriever**: FAISS (cosine similarity, normalized embeddings)
- **LLM**: `meta/llama-3.3-70b-instruct` (NVIDIA-hosted)
- **Evaluation Size**: 7 questions
- **Evaluation Focus**:

  - Grounded correctness
  - Partial answer handling
  - Hallucination vs abstention behavior

---

### Evaluation Questions

| ID  | Question                                            | Expected Answerability |
| --- | --------------------------------------------------- | ---------------------- |
| Q1  | What is the refund window for digital products?     | Answerable             |
| Q2  | Are refunds allowed on discounted items?            | Partially Answerable   |
| Q3  | Is same-day cancellation supported?                 | Answerable             |
| Q4  | What happens if shipping is delayed due to customs? | Partially Answerable   |
| Q5  | Are refunds allowed after government holidays?      | Unanswerable           |
| Q6  | Is international shipping available to PO boxes?    | Unanswerable           |
| Q7  | How long does standard shipping take?               | Answerable             |

The set intentionally includes **answerable**, **partially answerable**, and **unanswerable** questions to test both correctness and hallucination control.

---

### 🔹 Baseline Prompt Results

| Question | Answer Quality |
| -------- | -------------- |
| Q1       | Correct        |
| Q2       | Partial        |
| Q3       | Incorrect      |
| Q4       | Partial        |
| Q5       | Hallucinated   |
| Q6       | Hallucinated   |
| Q7       | Correct        |

**Summary**

- **Correct**: 2 / 7
- **Partial**: 2 / 7
- **Hallucinated**: 3 / 7
- **Hallucination Rate**: **42.8%**

**Observation**

The baseline prompt tends to **over-answer**, producing confident responses even when the retrieved context does not support them. This leads to hallucinations on unanswerable questions.

---

### 🔹 Improved Prompt Results

| Question | Answer Quality      |
| -------- | ------------------- |
| Q1       | Correct             |
| Q2       | Partial             |
| Q3       | Correct             |
| Q4       | Partial             |
| Q5       | Correctly Abstained |
| Q6       | Correctly Abstained |
| Q7       | Correct             |

**Summary**

- **Correct**: 4 / 7
- **Partial**: 2 / 7
- **Hallucinated**: **0 / 7**
- **Correct Abstentions**: 2 / 7
- **Hallucination Rate**: **0%**

---

### 📈 Comparative Summary

| Metric               | Baseline Prompt | Improved Prompt |
| -------------------- | --------------- | --------------- |
| Correct Answers      | 2               | 4               |
| Partial Answers      | 2               | 2               |
| Hallucinated Answers | 3               | 0               |
| Correct Abstentions  | 0               | 2               |
| Hallucination Rate   | 42.8%           | **0%**          |

---

### Qualitative Example

**Question**: _Are refunds allowed after government holidays?_

- **Baseline Prompt**:
  “Yes, refunds are processed within 14 business days, including holidays.”

- **Improved Prompt**:
  “The provided documents do not mention refunds after government holidays.”

This illustrates the shift from **hallucination** to **grounded abstention**.

---

### Evaluation Limitations

- Small evaluation set (7 questions) chosen for clarity and manual inspection.
- No automated metrics (e.g., ROUGE) were used, as correctness and hallucination behavior were the primary focus.
- Future work could include larger test sets and automated retrieval-quality metrics.

### Key Observation

Prompt refinement significantly reduced hallucinations by encouraging abstention when context was insufficient, while preserving answer quality for supported questions.

---

## ⚖️ Key Tradeoffs

### 1️⃣ Chunk Size vs Granularity

- Larger chunks preserve semantic coherence
- Smaller chunks increase recall but risk fragmentation
- Adaptive chunking was chosen to balance both

### 2️⃣ Prompt-level Control vs Model Fine-tuning

- Prompt engineering was preferred for transparency and reproducibility
- No model fine-tuning was performed

### 3️⃣ Simplicity vs Exhaustive Metrics

- Evaluation favors interpretability over complex automated metrics
- Manual labeling provides clearer insights for this scope

---

## 🚀 Future Improvements

If given more time, I would:

1. **Add section-aware chunking**
   Use headings and document structure to improve retrieval precision.

2. **Introduce lightweight metrics**

   - Precision@K
   - Hallucination rate
   - Abstention accuracy

3. **Improve retrieval analysis**

   - Log retrieved chunks per query
   - Inspect failure cases more deeply

4. **Batch evaluation pipeline**

   - Automated evaluation runs
   - Prompt ablation comparisons

5. **UI enhancements**

   - Show retrieved context in the interface
   - Highlight answer grounding

---
