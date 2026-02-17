import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "raw_data"


# -------------------------
# LOAD PRODUCTS
# -------------------------

def load_products():
    df = pd.read_csv(DATA_DIR / "products.csv")
    documents = []

    for _, row in df.iterrows():
        text = f"""
        Product ID: {row['product_id']}
        Title: {row['title']}
        Category: {row['category']}
        Brand: {row['brand']}
        Price: {row['price']}
        Stock: {row['stock']}

        Description:
        {row['description']}
        """

        documents.append({
            "text": text.strip(),
            "metadata": {
                "type": "product",
                "product_id": int(row["product_id"]),
                "category": row["category"],
                "brand": row["brand"],
                "price": float(row["price"])
            }
        })

    return documents


# -------------------------
# LOAD REVIEWS
# -------------------------

def load_reviews():
    df = pd.read_csv(DATA_DIR / "reviews.csv")
    documents = []

    for _, row in df.iterrows():
        text = f"""
        Product ID: {row['product_id']}
        Review:
        {row['review_text']}

        Rating: {row['rating']}
        Sentiment: {row['sentiment']}
        """

        documents.append({
            "text": text.strip(),
            "metadata": {
                "type": "review",
                "product_id": int(row["product_id"]),
                "rating": int(row["rating"]),
                "sentiment": row["sentiment"]
            }
        })

    return documents


# -------------------------
# LOAD TEXT FILES
# -------------------------

def _read_text_file(path: Path) -> str:
    """Read file content; try multiple encodings and path fallbacks."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except (OSError, UnicodeDecodeError):
            continue
    return ""


def load_text_file(filename, doc_type):
    # Prefer DATA_DIR (next to project root), then cwd/raw_data
    candidates = [DATA_DIR / filename]
    try:
        cwd_data = Path.cwd().resolve() / "raw_data" / filename
        if cwd_data not in candidates:
            candidates.append(cwd_data)
    except Exception:
        pass
    content = ""
    for path in candidates:
        if path.exists():
            content = _read_text_file(path)
            if content:
                break
    if not content and candidates:
        content = _read_text_file(candidates[0])  # retry first path with encodings
    return [{
        "text": content,
        "metadata": {
            "type": doc_type
        }
    }]


# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":
    products = load_products()
    reviews = load_reviews()
    faq = load_text_file("FAQ.txt", "faq")
    policy = load_text_file("return_policy.txt", "policy")

    print(f"Products: {len(products)}", flush=True)
    print(f"Reviews: {len(reviews)}", flush=True)
    print(f"FAQ Docs: {len(faq)}", flush=True)
    print(f"Policy Docs: {len(policy)}", flush=True)
