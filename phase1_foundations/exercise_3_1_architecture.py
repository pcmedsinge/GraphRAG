"""
Exercise 3.1: Graph RAG Architecture Overview
=============================================

Goal: Understand the complete Graph RAG architecture and how it differs
from traditional RAG at each stage.

This exercise will help you:
1. Understand the indexing pipeline
2. Learn about entity extraction and graph building
3. Understand community detection
4. Learn local vs global search strategies

Time: ~45 minutes (mostly reading and understanding)
"""

# =============================================================================
# GRAPH RAG ARCHITECTURE OVERVIEW
# =============================================================================

"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         GRAPH RAG ARCHITECTURE                                ║
║                    (Microsoft GraphRAG Implementation)                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                        INDEXING PIPELINE                                 │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  Raw Documents                                                                ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────┐                                                             ║
║  │  CHUNKING   │  Split documents into manageable pieces                     ║
║  │             │  (respecting semantic boundaries)                           ║
║  └──────┬──────┘                                                             ║
║         │                                                                     ║
║         ▼                                                                     ║
║  ┌─────────────────────┐                                                     ║
║  │  ENTITY EXTRACTION  │  LLM extracts entities from each chunk              ║
║  │                     │  - Names, types, descriptions                       ║
║  │  (uses LLM)         │  - Relationships between entities                   ║
║  └──────────┬──────────┘                                                     ║
║             │                                                                 ║
║             ▼                                                                 ║
║  ┌─────────────────────┐                                                     ║
║  │   GRAPH BUILDING    │  Create knowledge graph structure                   ║
║  │                     │  - Nodes = entities                                 ║
║  │                     │  - Edges = relationships                            ║
║  └──────────┬──────────┘                                                     ║
║             │                                                                 ║
║             ▼                                                                 ║
║  ┌─────────────────────┐                                                     ║
║  │ COMMUNITY DETECTION │  Group related entities into communities            ║
║  │                     │  - Uses Leiden algorithm                            ║
║  │  (Leiden Algorithm) │  - Hierarchical clustering                          ║
║  └──────────┬──────────┘                                                     ║
║             │                                                                 ║
║             ▼                                                                 ║
║  ┌─────────────────────┐                                                     ║
║  │ COMMUNITY SUMMARIES │  LLM generates summaries for each community         ║
║  │                     │  - What this group of entities is about             ║
║  │  (uses LLM)         │  - Key themes and relationships                     ║
║  └──────────┬──────────┘                                                     ║
║             │                                                                 ║
║             ▼                                                                 ║
║  ┌─────────────────────┐                                                     ║
║  │    EMBEDDINGS       │  Create vector embeddings for:                      ║
║  │                     │  - Entity descriptions                              ║
║  │                     │  - Relationship descriptions                        ║
║  │                     │  - Community summaries                              ║
║  │                     │  - Original text chunks                             ║
║  └──────────┬──────────┘                                                     ║
║             │                                                                 ║
║             ▼                                                                 ║
║       [INDEXED DATA]                                                          ║
║       - Parquet files with entities, relationships                           ║
║       - Community structures and summaries                                    ║
║       - Vector embeddings                                                     ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# =============================================================================
# QUERY PIPELINE
# =============================================================================

"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                           QUERY PIPELINE                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║                              User Query                                       ║
║                                  │                                            ║
║                                  ▼                                            ║
║                    ┌─────────────────────────┐                               ║
║                    │     QUERY ROUTING       │                               ║
║                    │  (Decide search type)   │                               ║
║                    └───────────┬─────────────┘                               ║
║                                │                                              ║
║              ┌─────────────────┴─────────────────┐                           ║
║              ▼                                   ▼                            ║
║     ┌─────────────────┐                 ┌─────────────────┐                  ║
║     │  LOCAL SEARCH   │                 │  GLOBAL SEARCH  │                  ║
║     │                 │                 │                 │                  ║
║     │ For specific    │                 │ For broad       │                  ║
║     │ entity-focused  │                 │ thematic        │                  ║
║     │ questions       │                 │ questions       │                  ║
║     └────────┬────────┘                 └────────┬────────┘                  ║
║              │                                   │                            ║
║              ▼                                   ▼                            ║
║     ┌─────────────────┐                 ┌─────────────────┐                  ║
║     │ 1. Find relevant│                 │ 1. Get community│                  ║
║     │    entities via │                 │    summaries    │                  ║
║     │    embedding    │                 │                 │                  ║
║     │    similarity   │                 │ 2. Map-reduce   │                  ║
║     │                 │                 │    across       │                  ║
║     │ 2. Expand to    │                 │    communities  │                  ║
║     │    neighbors    │                 │                 │                  ║
║     │    (graph       │                 │ 3. Synthesize   │                  ║
║     │    traversal)   │                 │    global view  │                  ║
║     │                 │                 │                 │                  ║
║     │ 3. Get source   │                 │                 │                  ║
║     │    text chunks  │                 │                 │                  ║
║     └────────┬────────┘                 └────────┬────────┘                  ║
║              │                                   │                            ║
║              └─────────────────┬─────────────────┘                           ║
║                                ▼                                              ║
║                    ┌─────────────────────┐                                   ║
║                    │   LLM GENERATION    │                                   ║
║                    │   Final answer      │                                   ║
║                    └─────────────────────┘                                   ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# =============================================================================
# LOCAL vs GLOBAL SEARCH - Deep Dive
# =============================================================================

def explain_local_search():
    """Explain local search strategy."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              LOCAL SEARCH                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  BEST FOR: Specific, entity-focused questions                                 ║
║                                                                               ║
║  Examples:                                                                    ║
║  • "What is the first-line treatment for Type 2 Diabetes?"                   ║
║  • "What are the side effects of Metformin?"                                 ║
║  • "How do SGLT2 inhibitors work?"                                           ║
║                                                                               ║
║  HOW IT WORKS:                                                                ║
║  ──────────────                                                               ║
║                                                                               ║
║  Step 1: Entity Retrieval                                                     ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  Query: "What treats diabetes?"                                       │    ║
║  │                         │                                             │    ║
║  │                         ▼                                             │    ║
║  │  Embedding similarity search on entity descriptions                   │    ║
║  │                         │                                             │    ║
║  │                         ▼                                             │    ║
║  │  Top entities: [Type 2 Diabetes, Metformin, SGLT2 inhibitors, ...]   │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  Step 2: Graph Expansion (Neighbors)                                          ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │                                                                       │    ║
║  │      [Metformin]←──TREATS──[Diabetes]──TREATED_BY──→[SGLT2]          │    ║
║  │           │                    │                        │             │    ║
║  │      MONITORED_BY          CAUSES               PROTECTS              │    ║
║  │           ↓                    ↓                        ↓             │    ║
║  │       [HbA1c]              [CKD]                   [Kidney]           │    ║
║  │                                                                       │    ║
║  │  → Include 1-2 hop neighbors for richer context                      │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  Step 3: Source Text Retrieval                                                ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  Find original text chunks that mention these entities               │    ║
║  │  → Provides detailed context and citations                           │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  Step 4: LLM Generation                                                       ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  Context = entities + relationships + source texts                   │    ║
║  │  → Generate focused, detailed answer                                 │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


def explain_global_search():
    """Explain global search strategy."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              GLOBAL SEARCH                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  BEST FOR: Broad, thematic questions requiring holistic understanding         ║
║                                                                               ║
║  Examples:                                                                    ║
║  • "What are the main themes in cardiovascular disease management?"          ║
║  • "Summarize the key considerations for treating diabetic patients"         ║
║  • "What patterns exist across treatment guidelines?"                        ║
║                                                                               ║
║  WHY TRADITIONAL RAG FAILS:                                                   ║
║  ──────────────────────────                                                   ║
║  • These questions don't have specific "matching" documents                  ║
║  • Information is distributed across MANY chunks                             ║
║  • Need to synthesize themes, not find specific facts                        ║
║                                                                               ║
║  HOW IT WORKS:                                                                ║
║  ──────────────                                                               ║
║                                                                               ║
║  Step 1: Community Selection                                                  ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  Communities are pre-computed clusters of related entities           │    ║
║  │                                                                       │    ║
║  │  Community 1: Diabetes Treatment                                      │    ║
║  │    [Diabetes, Metformin, SGLT2, HbA1c, Insulin, ...]                 │    ║
║  │                                                                       │    ║
║  │  Community 2: Cardiovascular Care                                     │    ║
║  │    [Heart Failure, ACE inhibitors, Beta blockers, BP, ...]           │    ║
║  │                                                                       │    ║
║  │  Community 3: Kidney Disease Management                               │    ║
║  │    [CKD, eGFR, Creatinine, Dialysis, ...]                            │    ║
║  │                                                                       │    ║
║  │  Each has a pre-generated SUMMARY                                    │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  Step 2: Map Phase                                                            ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  For each relevant community:                                         │    ║
║  │    - Use community summary as context                                 │    ║
║  │    - Ask LLM to extract relevant points for the query                │    ║
║  │    - Generate partial answer                                          │    ║
║  │                                                                       │    ║
║  │  Query: "Main themes in cardiovascular disease management?"           │    ║
║  │                                                                       │    ║
║  │  Community 1 → "Diabetes control is key for CV prevention..."        │    ║
║  │  Community 2 → "ACE inhibitors and beta blockers are foundational..."│    ║
║  │  Community 3 → "Kidney protection reduces CV events..."              │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  Step 3: Reduce Phase                                                         ║
║  ┌──────────────────────────────────────────────────────────────────────┐    ║
║  │  Combine all partial answers into coherent response                  │    ║
║  │  → Synthesize themes across communities                              │    ║
║  │  → Provide holistic, high-level answer                               │    ║
║  └──────────────────────────────────────────────────────────────────────┘    ║
║                                                                               ║
║  KEY INSIGHT:                                                                 ║
║  Community summaries act as "pre-compiled" knowledge about themes.           ║
║  This enables answering questions that require understanding the             ║
║  "forest" rather than individual "trees".                                    ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


def explain_community_detection():
    """Explain how community detection works."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                          COMMUNITY DETECTION                                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  WHAT: Automatically grouping related entities into clusters                  ║
║                                                                               ║
║  ALGORITHM: Leiden Algorithm (improved Louvain)                               ║
║  - Finds densely connected groups of nodes                                   ║
║  - Creates HIERARCHICAL communities (levels of granularity)                  ║
║                                                                               ║
║  EXAMPLE:                                                                     ║
║  ────────                                                                     ║
║                                                                               ║
║  Level 0 (Fine-grained):                                                      ║
║  ┌─────────────────────────────────────────────────────────────────────┐     ║
║  │  Community A: [Metformin, Type 2 Diabetes, HbA1c]                   │     ║
║  │  Community B: [SGLT2 inhibitors, Heart Failure, CKD]                │     ║
║  │  Community C: [ACE inhibitors, Hypertension, Potassium]             │     ║
║  │  Community D: [Beta blockers, Heart Rate, Carvedilol]               │     ║
║  └─────────────────────────────────────────────────────────────────────┘     ║
║                                                                               ║
║  Level 1 (Coarser):                                                           ║
║  ┌─────────────────────────────────────────────────────────────────────┐     ║
║  │  Community X: [A + B] - Diabetes & Complications                    │     ║
║  │  Community Y: [C + D] - Cardiovascular Management                   │     ║
║  └─────────────────────────────────────────────────────────────────────┘     ║
║                                                                               ║
║  Level 2 (Coarsest):                                                          ║
║  ┌─────────────────────────────────────────────────────────────────────┐     ║
║  │  Community Z: [X + Y] - Cardiometabolic Disease Management          │     ║
║  └─────────────────────────────────────────────────────────────────────┘     ║
║                                                                               ║
║  WHY THIS MATTERS:                                                            ║
║  ─────────────────                                                            ║
║  1. Global queries use community summaries (not individual entities)         ║
║  2. Different granularity levels support different query types               ║
║  3. Automatically discovers themes in the data                               ║
║  4. Enables "zoom in/zoom out" on the knowledge                              ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# COMPARISON TABLE
# =============================================================================

def print_comparison_table():
    """Print comparison between Traditional RAG and Graph RAG."""
    
    print("""
╔═══════════════════════════════════════════════════════════════════════════════════════╗
║                        TRADITIONAL RAG vs GRAPH RAG                                    ║
╠═══════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                        ║
║  ASPECT              │ TRADITIONAL RAG           │ GRAPH RAG                          ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Data Structure      │ Flat chunks + vectors     │ Knowledge graph + communities       ║
║                      │                           │ + vectors                           ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Retrieval Method    │ Vector similarity only    │ Graph traversal + vector            ║
║                      │                           │ similarity                          ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Relationship        │ Implicit (in text)        │ Explicit (edges in graph)           ║
║  Awareness           │                           │                                     ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Multi-hop           │ Difficult                 │ Natural (graph traversal)           ║
║  Reasoning           │                           │                                     ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Global Questions    │ Poor (only top-K chunks)  │ Good (community summaries)          ║
║                      │                           │                                     ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Indexing Cost       │ Low                       │ Higher (LLM calls for extraction)   ║
║                      │                           │                                     ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Query Cost          │ Low                       │ Medium (depends on search type)     ║
║                      │                           │                                     ║
║  ────────────────────┼───────────────────────────┼────────────────────────────────────║
║                      │                           │                                     ║
║  Best For            │ Simple Q&A                │ Complex, relationship-based         ║
║                      │ Single-document lookup    │ questions                           ║
║                      │                           │ Global summarization                ║
║                      │                           │ Multi-hop reasoning                 ║
║                                                                                        ║
╚═══════════════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Exercise 3.1: Graph RAG Architecture Overview")
    print("=" * 70)
    
    sections = [
        ("1. Architecture Overview", lambda: print(__doc__)),
        ("2. Local Search Deep Dive", explain_local_search),
        ("3. Global Search Deep Dive", explain_global_search),
        ("4. Community Detection", explain_community_detection),
        ("5. Comparison Table", print_comparison_table),
    ]
    
    for title, func in sections:
        print(f"\n{'=' * 70}")
        print(f"📚 {title}")
        print("=" * 70)
        func()
        input("\nPress Enter to continue...")
    
    print("\n" + "=" * 70)
    print("🎯 SUMMARY - When to Use Graph RAG")
    print("=" * 70)
    print("""
    USE GRAPH RAG when:
    ✓ Your data has rich relationships (healthcare, legal, financial)
    ✓ You need multi-hop reasoning
    ✓ You need to answer "big picture" questions
    ✓ Entity connections are important
    ✓ You have domain-specific terminology
    
    STICK WITH TRADITIONAL RAG when:
    ✓ Simple factual lookup
    ✓ Small, simple datasets
    ✓ Cost is a major constraint
    ✓ Relationships aren't important
    
    HEALTHCARE IS PERFECT FOR GRAPH RAG:
    ✓ Conditions relate to treatments
    ✓ Treatments have interactions and contraindications
    ✓ Patient context (comorbidities) matters
    ✓ Need to understand "which medication helps multiple conditions"
    
    Next up: Phase 2 - Hands-on with Microsoft GraphRAG!
    """)
