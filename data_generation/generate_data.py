import pandas as pd
import random
from faker import Faker
from pathlib import Path

# -------------------------------
# CONFIGURATION
# -------------------------------

NUM_PRODUCTS = 2000
REVIEWS_PER_PRODUCT = 20

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "raw_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fake = Faker()

CATEGORIES = [
    "Electronics",
    "Clothing",
    "Shoes",
    "Home Appliances",
    "Beauty",
    "Sports"
]

BRANDS = [
    "Nike",
    "Sony",
    "Samsung",
    "Adidas",
    "LG",
    "Apple",
    "Puma",
    "Philips"
]

# -------------------------------
# PRODUCT GENERATION
# -------------------------------

def generate_product(product_id: int) -> dict:
    category = random.choice(CATEGORIES)
    brand = random.choice(BRANDS)

    title = f"{brand} {fake.word().capitalize()} {category[:-1]}"

    description_template = f"""
    {title} is a premium {category.lower()} product designed for modern users.
    It offers superior performance, durability, and value for money.
    Ideal for daily use and long-term reliability.
    """

    return {
        "product_id": product_id,
        "title": title,
        "category": category,
        "brand": brand,
        "price": random.randint(500, 5000),
        "rating": round(random.uniform(3.0, 5.0), 1),
        "stock": random.randint(0, 200),
        "description": description_template.strip()
    }


def generate_products():
    print("Generating products...")
    return [generate_product(i) for i in range(1, NUM_PRODUCTS + 1)]


# -------------------------------
# REVIEW GENERATION
# -------------------------------

POSITIVE_REVIEWS = [
    "Excellent product, highly recommend!",
    "Great value for money.",
    "Very satisfied with the quality.",
    "Amazing performance and durability.",
    "Exceeded my expectations."
]

NEGATIVE_REVIEWS = [
    "Not satisfied with the quality.",
    "Stopped working sooner than expected.",
    "Not worth the price.",
    "Very disappointing purchase.",
    "Would not recommend this product."
]

NEUTRAL_REVIEWS = [
    "Product is decent for the price.",
    "Average experience overall.",
    "Does the job as expected.",
    "Nothing extraordinary.",
    "Fair quality product."
]


def generate_review(product_id: int) -> dict:
    sentiment = random.choice(["positive", "negative", "neutral"])

    if sentiment == "positive":
        review_text = random.choice(POSITIVE_REVIEWS)
        rating = random.randint(4, 5)
    elif sentiment == "negative":
        review_text = random.choice(NEGATIVE_REVIEWS)
        rating = random.randint(1, 2)
    else:
        review_text = random.choice(NEUTRAL_REVIEWS)
        rating = random.randint(3, 4)

    return {
        "product_id": product_id,
        "review_text": review_text + " " + fake.sentence(),
        "rating": rating,
        "sentiment": sentiment
    }


def generate_reviews(products):
    print("Generating reviews...")
    reviews = []

    for product in products:
        for _ in range(REVIEWS_PER_PRODUCT):
            reviews.append(generate_review(product["product_id"]))

    return reviews


# -------------------------------
# MAIN EXECUTION
# -------------------------------

def main():
    products = generate_products()
    reviews = generate_reviews(products)

    products_df = pd.DataFrame(products)
    reviews_df = pd.DataFrame(reviews)

    products_df.to_csv(OUTPUT_DIR / "products.csv", index=False)
    reviews_df.to_csv(OUTPUT_DIR / "reviews.csv", index=False)

    print(f"[OK] Generated {len(products)} products")
    print(f"[OK] Generated {len(reviews)} reviews")
    print("Files saved in raw_data/")


if __name__ == "__main__":
    main()
