"""
Exercise 1.1: Traditional RAG System (Refresher)
================================================

Goal: Build a simple traditional RAG system with healthcare data to establish
a baseline before we explore Graph RAG.

This exercise will help you:
1. Refresh your understanding of traditional RAG
2. See how it handles healthcare queries
3. Identify limitations we'll address with Graph RAG

Time: ~45 minutes
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =============================================================================
# STEP 1: Sample Healthcare Data
# =============================================================================
# These are simplified clinical guidelines for demonstration
# In real scenarios, you'd load from PDFs, documents, etc.

HEALTHCARE_DOCUMENTS = [
    {
        "id": "doc1",
        "content": """
        Diabetes Type 2 Management Guidelines:
        - First-line treatment: Metformin 500mg twice daily
        - If HbA1c remains above 7% after 3 months, add second agent
        - Second-line options: SGLT2 inhibitors, GLP-1 agonists, DPP-4 inhibitors
        - Monitor kidney function before starting Metformin
        - Contraindicated in patients with eGFR < 30
        """,
        "metadata": {"topic": "diabetes", "type": "treatment_guideline"}
    },
    {
        "id": "doc2", 
        "content": """
        Hypertension Treatment Protocol:
        - Target blood pressure: < 130/80 mmHg for most adults
        - First-line medications: ACE inhibitors, ARBs, Calcium channel blockers, Thiazide diuretics
        - ACE inhibitors preferred in patients with diabetes or kidney disease
        - Do not combine ACE inhibitors with ARBs (increased risk of adverse effects)
        - Monitor potassium levels with ACE inhibitors and ARBs
        """,
        "metadata": {"topic": "hypertension", "type": "treatment_guideline"}
    },
    {
        "id": "doc3",
        "content": """
        Drug Interactions - Cardiovascular Medications:
        - Metformin + ACE inhibitors: Generally safe, may improve outcomes
        - Metformin + Contrast dye: Hold Metformin 48 hours before/after procedure
        - SGLT2 inhibitors + Diuretics: Increased risk of dehydration
        - GLP-1 agonists + Insulin: May need to reduce insulin dose
        - Beta blockers + Calcium channel blockers (non-dihydropyridine): Risk of bradycardia
        """,
        "metadata": {"topic": "drug_interactions", "type": "safety_guideline"}
    },
    {
        "id": "doc4",
        "content": """
        Heart Failure Management (HFrEF):
        - Foundational therapy: ACE inhibitor/ARB + Beta blocker + MRA
        - Add SGLT2 inhibitor regardless of diabetes status
        - Consider ARNI (sacubitril/valsartan) instead of ACE/ARB if tolerated
        - Diuretics for volume management (not mortality benefit)
        - Target heart rate < 70 bpm with beta blocker
        """,
        "metadata": {"topic": "heart_failure", "type": "treatment_guideline"}
    },
    {
        "id": "doc5",
        "content": """
        Chronic Kidney Disease in Diabetic Patients:
        - Screen annually with urine albumin and eGFR
        - ACE inhibitor or ARB is first-line for albuminuria
        - SGLT2 inhibitors provide renal protection (start if eGFR > 20)
        - Adjust Metformin dose based on eGFR
        - Avoid NSAIDs - can worsen kidney function
        - Finerenone may provide additional benefit in DKD
        """,
        "metadata": {"topic": "ckd_diabetes", "type": "treatment_guideline"}
    }
]


# =============================================================================
# STEP 2: Set up Vector Database (ChromaDB)
# =============================================================================

def setup_vector_db():
    """Initialize ChromaDB and create collection with healthcare documents."""
    
    # Use OpenAI embeddings
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small"
    )
    
    # Create ChromaDB client (persistent storage)
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Delete existing collection if it exists (for clean runs)
    try:
        chroma_client.delete_collection("healthcare_guidelines")
    except:
        pass
    
    # Create collection
    collection = chroma_client.create_collection(
        name="healthcare_guidelines",
        embedding_function=openai_ef,
        metadata={"description": "Healthcare clinical guidelines"}
    )
    
    # Add documents
    collection.add(
        ids=[doc["id"] for doc in HEALTHCARE_DOCUMENTS],
        documents=[doc["content"] for doc in HEALTHCARE_DOCUMENTS],
        metadatas=[doc["metadata"] for doc in HEALTHCARE_DOCUMENTS]
    )
    
    print(f"✅ Added {len(HEALTHCARE_DOCUMENTS)} documents to vector database")
    return collection


# =============================================================================
# STEP 3: Traditional RAG Query Function
# =============================================================================

def traditional_rag_query(collection, query: str, n_results: int = 3) -> str:
    """
    Perform traditional RAG: retrieve relevant chunks and generate answer.
    """
    
    # Step 1: Retrieve relevant documents
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    
    # Step 2: Build context from retrieved documents
    context = "\n\n---\n\n".join(results['documents'][0])
    
    # Step 3: Generate answer using LLM
    system_prompt = """You are a healthcare clinical decision support assistant. 
    Answer questions based ONLY on the provided context. 
    If the context doesn't contain enough information, say so.
    Always cite which guideline or document your answer comes from."""
    
    user_prompt = f"""Context:
{context}

Question: {query}

Please provide a clear, accurate answer based on the clinical guidelines above."""

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1
    )
    
    return response.choices[0].message.content, results['documents'][0]


# =============================================================================
# STEP 4: Test with Various Queries
# =============================================================================

def run_exercise():
    """Run the exercise with sample queries."""
    
    print("=" * 60)
    print("Exercise 1.1: Traditional RAG for Healthcare")
    print("=" * 60)
    
    # Setup
    collection = setup_vector_db()
    
    # Test queries - from simple to complex
    test_queries = [
        # Simple factual query (RAG handles well)
        "What is the first-line treatment for Type 2 Diabetes?",
        
        # Query requiring understanding of relationships
        "What medications should I consider for a patient with both diabetes and hypertension?",
        
        # Query requiring multi-hop reasoning
        "A patient has diabetes, heart failure, and CKD with eGFR of 35. What medication would address all three conditions?",
        
        # Query about drug interactions across conditions
        "What are the potential interactions if a diabetic patient on Metformin needs a CT scan with contrast?",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"Query {i}: {query}")
        print("=" * 60)
        
        answer, retrieved_docs = traditional_rag_query(collection, query)
        
        print(f"\n📄 Retrieved {len(retrieved_docs)} documents")
        print(f"\n💡 Answer:\n{answer}")
        print("\n" + "-" * 40)
        input("Press Enter to continue to next query...")
    
    print("\n" + "=" * 60)
    print("🤔 REFLECTION QUESTIONS:")
    print("=" * 60)
    print("""
    1. Which queries did traditional RAG handle well?
    
    2. Which queries showed limitations? Why?
    
    3. For the complex query about diabetes + heart failure + CKD:
       - Did it connect SGLT2 inhibitors as beneficial for all three?
       - Did it consider the eGFR threshold for SGLT2 inhibitors?
    
    4. How would having explicit RELATIONSHIPS between:
       - Conditions ↔ Treatments
       - Treatments ↔ Contraindications  
       - Conditions ↔ Conditions (comorbidities)
       help answer these questions better?
    
    These limitations are exactly what Graph RAG addresses!
    """)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    run_exercise()
