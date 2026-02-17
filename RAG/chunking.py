from langchain.text_splitter import RecursiveCharacterTextSplitter
from RAG.loader import load_products, load_reviews, load_text_file


# -------------------------
# PRODUCT CHUNKING
# -------------------------

def chunk_products(product_docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunked = []

    for doc in product_docs:
        chunks = splitter.split_text(doc["text"])

        for chunk in chunks:
            chunked.append({
                "text": chunk,
                "metadata": doc["metadata"]
            })

    return chunked


# -------------------------
# REVIEWS (NO CHUNKING)
# -------------------------

def chunk_reviews(review_docs):
    return review_docs


# -------------------------
# FAQ CHUNKING
# -------------------------

def chunk_faq(faq_docs):
    chunked = []

    for doc in faq_docs:
        content = doc["text"]

        # Split by "Q." pattern safely
        sections = content.split("\nQ")

        for section in sections:
            section = section.strip()
            if len(section) < 50:
                continue

            chunked.append({
                "text": "Q" + section,
                "metadata": doc["metadata"]
            })

    return chunked


# -------------------------
# POLICY CHUNKING
# -------------------------

def chunk_policy(policy_docs):
    chunked = []

    for doc in policy_docs:
        content = doc["text"]

        # Split by numbered sections or headings
        sections = content.split("\n##")

        for section in sections:
            section = section.strip()
            if len(section) < 50:
                continue

            chunked.append({
                "text": "## " + section,
                "metadata": doc["metadata"]
            })

    return chunked


# -------------------------
# MASTER PIPELINE
# -------------------------

def build_all_chunks():
    products = load_products()
    reviews = load_reviews()
    faq = load_text_file("FAQ.txt", "faq")
    policy = load_text_file("return_policy.txt", "policy")

    product_chunks = chunk_products(products)
    review_chunks = chunk_reviews(reviews)
    faq_chunks = chunk_faq(faq)
    policy_chunks = chunk_policy(policy)

    all_chunks = (
        product_chunks +
        review_chunks +
        faq_chunks +
        policy_chunks
    )

    return all_chunks


# -------------------------
# MAIN TEST
# -------------------------

if __name__ == "__main__":
    chunks = build_all_chunks()

    print(f"Total chunks created: {len(chunks)}")
    print("\nSample chunk:\n")
    print(chunks[0]["text"])
    print("\nMetadata:\n", chunks[0]["metadata"])
