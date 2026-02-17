import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from RAG.chunking import build_all_chunks

# -------------------------
# LOAD ENV
# -------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

print("Starting indexing script...")
print("OpenAI Key Loaded:", bool(OPENAI_API_KEY))
print("Pinecone Key Loaded:", bool(PINECONE_API_KEY))

client = OpenAI(api_key=OPENAI_API_KEY)

pc = Pinecone(api_key=PINECONE_API_KEY)

INDEX_NAME = "ecommerce-rag"


# -------------------------
# CREATE INDEX IF NOT EXISTS
# -------------------------

if INDEX_NAME not in [index.name for index in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,  # OpenAI text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"  # change if different
        )
    )

index = pc.Index(INDEX_NAME)


# -------------------------
# EMBEDDING FUNCTION
# -------------------------

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


# -------------------------
# INDEX DOCUMENTS
# -------------------------

def index_documents():
    chunks = build_all_chunks()
    print(f"Total chunks to index: {len(chunks)}")

    vectors = []

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk["text"])

        vectors.append({
            "id": f"doc-{i}",
            "values": embedding,
            "metadata": chunk["metadata"] | {"text": chunk["text"]}
        })

        # Batch upsert every 100
        if len(vectors) == 100:
            index.upsert(vectors)
            vectors = []
            print(f"Indexed {i + 1} documents")

    # Insert remaining
    if vectors:
        index.upsert(vectors)

    print("✅ Indexing complete")


if __name__ == "__main__":
    index_documents()
