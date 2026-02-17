# 🛒 Enterprise RAG Chatbot for E-Commerce

An end-to-end **Enterprise Retrieval-Augmented Generation (RAG)** system built using:

* OpenAI Embeddings (`text-embedding-3-small`)
* Pinecone Vector Database
* LangChain-based Chunking
* Gradio Chat Interface
* uv (modern Python package manager)

This project simulates a real-world e-commerce AI assistant capable of answering:

* 📦 Product-related questions
* ⭐ Customer review insights
* ❓ FAQ queries
* 🔁 Return & refund policy questions

---

# 🚀 What is RAG?

RAG (Retrieval-Augmented Generation) is a technique where:

1. Company data is converted into vector embeddings.
2. These embeddings are stored in a vector database.
3. When a user asks a question:

   * The question is embedded.
   * Similar content is retrieved from the vector database.
4. The retrieved context is passed to a Large Language Model (LLM).
5. The LLM generates a context-aware, grounded response.

This reduces hallucinations and ensures answers are based on real data.

---

# 🧠 End-to-End Flow

```
Raw Data
│
├── products.csv
├── reviews.csv
├── FAQ.txt
├── return_policy.txt
│
↓
Loader → Structured Documents
↓
Chunking (different strategies per data type)
↓
OpenAI Embeddings (1536-dim vectors)
↓
Pinecone Vector Database
↓
Retriever (Similarity Search)
↓
GPT-4o-mini
↓
Gradio Chat Interface
```

---

# 📂 Project Structure

```
RAG_CHAT/
│
├── raw_data/
│   ├── products.csv
│   ├── reviews.csv
│   ├── FAQ.txt
│   └── return_policy.txt
│
├── data_generation/
│   └── generate_data.py
│
├── RAG/
│   ├── __init__.py
│   ├── loader.py
│   ├── chunking.py
│   ├── indexing.py
│   ├── retriever.py
│   └── chat.py
│
├── app.py
├── .env
├── pyproject.toml
└── README.md
```

---

# 🏗 Step-by-Step Implementation

## 1️⃣ Data Generation

We generated:

* 2,000 Products
* 40,000 Reviews
* Large FAQ document
* Detailed Return Policy document

Products and reviews are stored as CSV.
FAQ and policy are stored as text files.

This simulates enterprise-scale structured + unstructured data.

---

## 2️⃣ Loader

The loader:

* Reads CSV and TXT files
* Converts them into structured documents
* Attaches metadata

Example metadata:

```python
{
  "type": "product",
  "product_id": 101,
  "category": "Electronics",
  "brand": "Samsung",
  "price": 999.0
}
```

---

## 3️⃣ Chunking Strategy

Different chunking strategies were applied:

### 📦 Products

* Recursive chunking
* 600 token size
* 100 token overlap

### ⭐ Reviews

* No chunking (already small)

### ❓ FAQ

* Split by question blocks

### 🔁 Policy

* Split by section headers

Total chunks generated: ~42,000

---

## 4️⃣ Embeddings

We use:

```
text-embedding-3-small
```

Each chunk is converted into a 1536-dimensional vector.

Embeddings capture semantic meaning, allowing similarity-based search.

---

## 5️⃣ Pinecone Vector Database

We create a Pinecone index:

* Dimension: 1536
* Metric: Cosine similarity
* Serverless deployment

All chunk vectors are stored with metadata.

---

## 6️⃣ Retrieval

When a user asks a question:

1. Query → Embedding
2. Pinecone similarity search
3. Retrieve top_k relevant chunks
4. Format retrieved context

---

## 7️⃣ RAG Response Generation

The retrieved context is passed to GPT-4o-mini with strict rules:

* Answer ONLY using provided context
* If information not found → respond:

  > "I don't have enough information to answer that."
* Be concise and professional
* Use source type (product/review/faq/policy)

This significantly reduces hallucination.

---

## 8️⃣ Gradio Chat Interface

We implemented a simple and interactive UI using Gradio.

Users can ask:

* Product-specific queries
* Review-based questions
* FAQ queries
* Return/refund policy questions

---

# ⚙️ Setup Instructions

## 1️⃣ Install Dependencies

Using uv:

```bash
uv sync
```

---

## 2️⃣ Add Environment Variables

Create `.env` file:

```
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
```

---

## 3️⃣ Index Data

```bash
uv run python -m RAG.indexing
```

This will:

* Generate embeddings
* Store vectors in Pinecone

---

## 4️⃣ Run Chat App

```bash
uv run app.py
```

Open browser:

```
http://127.0.0.1:7860
```

---

# 🧪 Example Queries

* What is the return window?
* Are personal care products returnable?
* What do customers say about Samsung home appliances?
* Show products under 1000
* What is the refund process?

---

# 🎯 Key Features

* End-to-end RAG architecture
* Enterprise-style modular design
* Metadata-aware retrieval
* Large-scale simulated dataset
* Strict hallucination control
* Vector similarity search
* Clean separation of components
* Interactive UI

---

# 📈 Future Improvements

* Metadata filtering (price/category filters)
* Re-ranking model integration
* Streaming responses
* Async batch embeddings
* FastAPI backend
* Monitoring & evaluation metrics
* Cloud deployment

---

# 🧑‍💻 Technologies Used

* Python
* OpenAI API
* Pinecone
* LangChain
* Gradio
* uv

---

# 🏆 What This Project Demonstrates

* Complete RAG pipeline implementation
* Vector database integration
* Embedding generation
* Advanced chunking strategies
* Prompt engineering
* Real-world architecture design
* Enterprise-level AI system structure

---

# 📄 License

This project is built for educational and demonstration purposes.

```

---

You can copy everything above directly into `README.md`.

If you want, I can now:
- Add an architecture diagram section
- Add system design explanation
- Add cost estimation section
- Add performance metrics section
- Make it resume-optimized

Tell me what level you want to push it to 🚀
```
