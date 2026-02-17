import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone
from typing import List

# -------------------------
# LOAD ENV
# -------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

INDEX_NAME = "ecommerce-rag"
index = pc.Index(INDEX_NAME)


# -------------------------
# EMBED QUERY
# -------------------------

def embed_query(query: str) -> List[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    return response.data[0].embedding


# -------------------------
# SEARCH PINECONE
# -------------------------

def search(query: str, top_k: int = 5, filter_dict: dict = None):
    query_embedding = embed_query(query)

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        filter=filter_dict
    )

    return results["matches"]


# -------------------------
# FORMAT CONTEXT
# -------------------------

def format_context(matches):
    context = ""

    for i, match in enumerate(matches):
        context += f"\n--- Result {i+1} ---\n"
        context += match["metadata"]["text"]
        context += "\n"

    return context


# -------------------------
# MAIN TEST
# -------------------------

def _run_test(query: str = None):
    if query is None:
        query = input("Enter your query: ")
    matches = search(query, top_k=5)
    print("\nTop Matches:\n", flush=True)
    for match in matches:
        print("Score:", match["score"], flush=True)
        print(match["metadata"]["type"], flush=True)
        print("-" * 50, flush=True)
    print("\nContext:\n", flush=True)
    print(format_context(matches), flush=True)
    return matches


if __name__ == "__main__":
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else None
    _run_test(query)
