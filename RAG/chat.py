from openai import OpenAI
import os
from dotenv import load_dotenv
from RAG.retriever import search, format_context

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Keywords that suggest the user is asking about policy/returns/shipping
POLICY_KEYWORDS = ("return", "policy", "refund", "shipping", "exchange", "damaged", "defective", "replace")


def generate_answer(query: str, top_k: int = 15) -> str:
    query_lower = query.lower()
    # For policy-related questions, fetch policy chunks first so they appear in context
    if any(kw in query_lower for kw in POLICY_KEYWORDS):
        policy_matches = search(query, top_k=5, filter_dict={"type": {"$eq": "policy"}})
        main_matches = search(query, top_k=top_k)
        seen_ids = set()
        matches = []
        for m in policy_matches:
            vid = m.get("id")
            if vid and vid not in seen_ids:
                seen_ids.add(vid)
                matches.append(m)
        for m in main_matches:
            vid = m.get("id")
            if vid and vid not in seen_ids and len(matches) < top_k:
                seen_ids.add(vid)
                matches.append(m)
    else:
        matches = search(query, top_k=top_k)
    context = format_context(matches)

    system = """You are a helpful e-commerce assistant. Answer the user's question using only the provided context from products, reviews, FAQ, or policies. If the context doesn't contain enough information, say so. Be concise and accurate."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return response.choices[0].message.content or "I couldn't generate an answer."
