"""
Test script for chunking.py
Tests all chunking functions and the master pipeline
"""

from RAG.chunking import (
    chunk_products,
    chunk_reviews,
    chunk_faq,
    chunk_policy,
    build_all_chunks
)
from RAG.loader import load_products, load_reviews, load_text_file


def test_chunk_products():
    """Test product chunking"""
    print("\n" + "="*60)
    print("Testing chunk_products()")
    print("="*60)
    
    products = load_products()
    print(f"Loaded {len(products)} products")
    
    # Test with first few products
    test_products = products[:3]
    chunks = chunk_products(test_products)
    
    print(f"\nChunked {len(test_products)} products into {len(chunks)} chunks")
    
    # Verify structure
    assert all("text" in chunk for chunk in chunks), "All chunks must have 'text'"
    assert all("metadata" in chunk for chunk in chunks), "All chunks must have 'metadata'"
    
    # Verify metadata preservation
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {i+1}:")
        print(f"  Length: {len(chunk['text'])} chars")
        print(f"  Metadata type: {chunk['metadata'].get('type')}")
        print(f"  Product ID: {chunk['metadata'].get('product_id')}")
        print(f"  Preview: {chunk['text'][:100]}...")
    
    print("\n[PASS] chunk_products() test passed!")


def test_chunk_reviews():
    """Test review chunking (should return as-is)"""
    print("\n" + "="*60)
    print("Testing chunk_reviews()")
    print("="*60)
    
    reviews = load_reviews()
    print(f"Loaded {len(reviews)} reviews")
    
    # Test with first few reviews
    test_reviews = reviews[:5]
    chunks = chunk_reviews(test_reviews)
    
    print(f"\nProcessed {len(test_reviews)} reviews, got {len(chunks)} chunks")
    
    # Should return same number (no chunking)
    assert len(chunks) == len(test_reviews), "Reviews should not be chunked"
    
    # Verify structure
    assert all("text" in chunk for chunk in chunks), "All chunks must have 'text'"
    assert all("metadata" in chunk for chunk in chunks), "All chunks must have 'metadata'"
    
    # Show sample
    print(f"\nSample review chunk:")
    print(f"  Length: {len(chunks[0]['text'])} chars")
    print(f"  Metadata: {chunks[0]['metadata']}")
    print(f"  Preview: {chunks[0]['text'][:150]}...")
    
    print("\n[PASS] chunk_reviews() test passed!")


def test_chunk_faq():
    """Test FAQ chunking"""
    print("\n" + "="*60)
    print("Testing chunk_faq()")
    print("="*60)
    
    faq = load_text_file("FAQ.txt", "faq")
    print(f"Loaded {len(faq)} FAQ document(s)")
    print(f"Original FAQ length: {len(faq[0]['text'])} chars")
    
    chunks = chunk_faq(faq)
    print(f"\nChunked into {len(chunks)} FAQ chunks")
    
    # Verify structure
    assert all("text" in chunk for chunk in chunks), "All chunks must have 'text'"
    assert all("metadata" in chunk for chunk in chunks), "All chunks must have 'metadata'"
    
    # Verify chunks start with "Q"
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nFAQ Chunk {i+1}:")
        print(f"  Length: {len(chunk['text'])} chars")
        print(f"  Starts with 'Q': {chunk['text'].startswith('Q')}")
        print(f"  Metadata type: {chunk['metadata'].get('type')}")
        print(f"  Preview: {chunk['text'][:120]}...")
    
    print("\n[PASS] chunk_faq() test passed!")


def test_chunk_policy():
    """Test policy chunking"""
    print("\n" + "="*60)
    print("Testing chunk_policy()")
    print("="*60)
    
    policy = load_text_file("return_policy.txt", "policy")
    print(f"Loaded {len(policy)} policy document(s)")
    print(f"Original policy length: {len(policy[0]['text'])} chars")
    
    chunks = chunk_policy(policy)
    print(f"\nChunked into {len(chunks)} policy chunks")
    
    # Verify structure
    assert all("text" in chunk for chunk in chunks), "All chunks must have 'text'"
    assert all("metadata" in chunk for chunk in chunks), "All chunks must have 'metadata'"
    
    # Verify chunks start with "##"
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nPolicy Chunk {i+1}:")
        print(f"  Length: {len(chunk['text'])} chars")
        print(f"  Starts with '##': {chunk['text'].startswith('##')}")
        print(f"  Metadata type: {chunk['metadata'].get('type')}")
        print(f"  Preview: {chunk['text'][:120]}...")
    
    print("\n[PASS] chunk_policy() test passed!")


def test_build_all_chunks():
    """Test the master pipeline"""
    print("\n" + "="*60)
    print("Testing build_all_chunks()")
    print("="*60)
    
    all_chunks = build_all_chunks()
    
    print(f"\nTotal chunks created: {len(all_chunks)}")
    
    # Count by type
    type_counts = {}
    for chunk in all_chunks:
        chunk_type = chunk['metadata'].get('type', 'unknown')
        type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
    
    print("\nChunks by type:")
    for chunk_type, count in sorted(type_counts.items()):
        print(f"  {chunk_type}: {count}")
    
    # Verify structure
    assert all("text" in chunk for chunk in all_chunks), "All chunks must have 'text'"
    assert all("metadata" in chunk for chunk in all_chunks), "All chunks must have 'metadata'"
    
    # Show sample from each type
    print("\nSample chunks by type:")
    seen_types = set()
    for chunk in all_chunks:
        chunk_type = chunk['metadata'].get('type', 'unknown')
        if chunk_type not in seen_types:
            seen_types.add(chunk_type)
            print(f"\n  {chunk_type.upper()}:")
            print(f"    Length: {len(chunk['text'])} chars")
            print(f"    Metadata: {chunk['metadata']}")
            print(f"    Preview: {chunk['text'][:100]}...")
    
    print("\n[PASS] build_all_chunks() test passed!")


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("CHUNKING.PY TEST SUITE")
    print("="*60)
    
    try:
        test_chunk_products()
        test_chunk_reviews()
        test_chunk_faq()
        test_chunk_policy()
        test_build_all_chunks()
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED!")
        print("="*60)
        
    except Exception as e:
        print(f"\n[FAIL] TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
