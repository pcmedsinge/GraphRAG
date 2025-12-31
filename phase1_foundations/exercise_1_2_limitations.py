"""
Exercise 1.2: Identifying Traditional RAG Limitations
=====================================================

Goal: Understand WHY traditional RAG struggles with complex healthcare queries
and document the specific limitations that Graph RAG addresses.

This exercise will help you:
1. Analyze specific failure modes of traditional RAG
2. Understand the concept of "lost in the middle"
3. See why relationship-aware retrieval matters

Time: ~30 minutes
"""

# =============================================================================
# LIMITATION 1: No Relationship Awareness
# =============================================================================
"""
Traditional RAG treats documents as independent chunks.
It cannot understand:
- Drug A TREATS Condition B
- Drug A INTERACTS_WITH Drug C
- Condition X OFTEN_OCCURS_WITH Condition Y

Example scenario:
Q: "What medication helps with diabetes, heart failure, AND kidney disease?"

Traditional RAG might retrieve:
- Chunk about diabetes mentioning SGLT2 inhibitors
- Chunk about heart failure mentioning SGLT2 inhibitors  
- Chunk about CKD mentioning SGLT2 inhibitors

But it retrieves them as SEPARATE facts. The LLM has to:
1. Notice SGLT2 appears in all three
2. Synthesize that it's the SAME drug class
3. Make the connection

Graph RAG would have:
SGLT2_inhibitors --[TREATS]--> Diabetes
SGLT2_inhibitors --[TREATS]--> Heart_Failure  
SGLT2_inhibitors --[PROTECTS]--> Kidney

The relationship is EXPLICIT, not implicit.
"""

# =============================================================================
# LIMITATION 2: Multi-hop Reasoning is Hard
# =============================================================================
"""
Complex clinical questions require following chains of relationships:

Q: "Can a patient on Metformin safely take an ACE inhibitor?"

Reasoning chain needed:
1. Metformin is used for Diabetes
2. ACE inhibitors are used for Hypertension AND protect kidneys
3. Many diabetic patients develop kidney issues
4. Metformin + ACE inhibitor is generally safe (even beneficial)
5. BUT - need to monitor kidney function for Metformin

This requires:
- Understanding Metformin → Diabetes → Kidney_Risk
- Understanding ACE_inhibitor → Kidney_Protection
- Finding the intersection

Traditional RAG retrieves by SIMILARITY to query.
It might miss documents that are 2-3 hops away but crucial.
"""

# =============================================================================
# LIMITATION 3: Global Understanding (The Forest vs Trees)
# =============================================================================
"""
Q: "What are the main themes in managing cardiovascular risk in diabetic patients?"

This requires GLOBAL understanding across many documents:
- Diabetes management guidelines
- Hypertension guidelines  
- Heart failure guidelines
- CKD guidelines
- Drug interaction guides

Traditional RAG retrieves TOP-K similar chunks.
It gets individual trees, not the forest view.

Graph RAG uses "community detection" to identify clusters of related concepts
and can provide summaries at different levels of abstraction.
"""

# =============================================================================
# LIMITATION 4: Contradictions and Nuances
# =============================================================================
"""
Healthcare is full of conditional logic:

"Use Drug A... UNLESS patient has Condition X"
"Drug B is preferred... EXCEPT when combined with Drug C"

Traditional RAG might retrieve:
- "Use SGLT2 inhibitors for diabetic kidney disease"
- "SGLT2 inhibitors increase UTI risk"

Without understanding the relationship:
- SGLT2 --[TREATS]--> DKD (with context: eGFR > 20)
- SGLT2 --[INCREASES_RISK]--> UTI (with context: especially in women)

The nuanced contraindications get lost.
"""

# =============================================================================
# VISUAL COMPARISON
# =============================================================================

def print_comparison():
    """Visual comparison of Traditional RAG vs Graph RAG."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    TRADITIONAL RAG vs GRAPH RAG                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  TRADITIONAL RAG:                                                             ║
║  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐                          ║
║  │ Chunk 1 │  │ Chunk 2 │  │ Chunk 3 │  │ Chunk 4 │   ← Independent chunks   ║
║  └─────────┘  └─────────┘  └─────────┘  └─────────┘                          ║
║       ↓            ↓            ↓            ↓                                ║
║  [Embedding]  [Embedding]  [Embedding]  [Embedding]                          ║
║       ↓            ↓            ↓            ↓                                ║
║  ════════════════════════════════════════════════                            ║
║              VECTOR SIMILARITY SEARCH                                         ║
║  ════════════════════════════════════════════════                            ║
║       ↓                                                                       ║
║  Top-K most similar → LLM → Answer                                           ║
║                                                                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  GRAPH RAG:                                                                   ║
║                                                                               ║
║         [Metformin]──TREATS──→[Diabetes]                                     ║
║              │                     │                                          ║
║         INTERACTS              CAUSES                                         ║
║              ↓                     ↓                                          ║
║        [Contrast]           [Kidney Risk]←──PROTECTS──[ACE Inhibitor]        ║
║                                   │                          │                ║
║                               MONITORED_BY               TREATS               ║
║                                   ↓                          ↓                ║
║                               [eGFR Test]           [Hypertension]           ║
║                                                                               ║
║  Query → Entity Extraction → Graph Traversal → Context Building → Answer     ║
║                                                                               ║
║  ✓ Relationships are EXPLICIT                                                ║
║  ✓ Multi-hop reasoning is NATURAL                                            ║
║  ✓ Can aggregate across communities                                          ║
║  ✓ Captures nuances and conditions                                           ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# HEALTHCARE-SPECIFIC GRAPH RELATIONSHIPS
# =============================================================================

def show_healthcare_graph_potential():
    """Show what a healthcare knowledge graph might capture."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║              HEALTHCARE KNOWLEDGE GRAPH - RELATIONSHIP TYPES                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  ENTITY TYPES:                                                                ║
║  ├── Condition (Diabetes, Hypertension, CKD, Heart Failure)                  ║
║  ├── Medication (Metformin, Lisinopril, Empagliflozin)                       ║
║  ├── Drug_Class (SGLT2 inhibitors, ACE inhibitors, Beta blockers)            ║
║  ├── Lab_Test (HbA1c, eGFR, Blood Pressure)                                  ║
║  ├── Symptom (Fatigue, Edema, Shortness of breath)                           ║
║  └── Procedure (CT with contrast, Dialysis)                                   ║
║                                                                               ║
║  RELATIONSHIP TYPES:                                                          ║
║  ├── TREATS (Medication → Condition)                                          ║
║  ├── BELONGS_TO (Medication → Drug_Class)                                     ║
║  ├── CONTRAINDICATED_IN (Medication → Condition)                              ║
║  ├── INTERACTS_WITH (Medication → Medication)                                 ║
║  ├── CAUSES (Condition → Condition, Medication → Side_Effect)                ║
║  ├── MONITORED_BY (Medication → Lab_Test)                                     ║
║  ├── INDICATES (Symptom → Condition)                                          ║
║  ├── COMORBID_WITH (Condition → Condition)                                    ║
║  └── REQUIRES_CAUTION (Medication → Procedure)                                ║
║                                                                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  EXAMPLE TRAVERSAL:                                                           ║
║                                                                               ║
║  Query: "Safe medications for diabetic patient with kidney disease?"          ║
║                                                                               ║
║  1. Find: Diabetes, CKD (conditions mentioned)                                ║
║  2. Traverse: Diabetes ←[TREATS]─ ? (find all treatments)                     ║
║  3. Filter: ? ─[CONTRAINDICATED_IN]→ CKD (remove unsafe)                     ║
║  4. Bonus: ? ─[PROTECTS]→ Kidney (find kidney-protective)                    ║
║  5. Result: SGLT2 inhibitors (treats diabetes + protects kidney)             ║
║             ACE inhibitors (protects kidney, often co-prescribed)            ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Exercise 1.2: Understanding Traditional RAG Limitations")
    print("=" * 70)
    
    print("\n📊 VISUAL COMPARISON:\n")
    print_comparison()
    
    input("\nPress Enter to see healthcare graph potential...")
    
    print("\n🏥 HEALTHCARE KNOWLEDGE GRAPH POTENTIAL:\n")
    show_healthcare_graph_potential()
    
    print("\n" + "=" * 70)
    print("📝 KEY TAKEAWAYS:")
    print("=" * 70)
    print("""
    1. Traditional RAG is SIMILARITY-based
       → Good for "find documents about X"
       → Struggles with "how does X relate to Y?"
    
    2. Graph RAG is RELATIONSHIP-based  
       → Explicitly models entity connections
       → Natural multi-hop reasoning
       → Can provide both local details AND global summaries
    
    3. Healthcare is INHERENTLY RELATIONAL
       → Conditions relate to treatments
       → Treatments have interactions
       → Patient context (comorbidities) matters
       → Graph RAG is a natural fit!
    
    4. Coming up in Exercise 2.1:
       → We'll BUILD a simple knowledge graph manually
       → See how relationships enable better reasoning
    """)
