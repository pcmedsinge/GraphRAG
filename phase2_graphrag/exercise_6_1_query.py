"""
Exercise 6.1: Local and Global Search with GraphRAG
===================================================

Goal: Learn to query your indexed healthcare knowledge graph
using both local and global search strategies.

This exercise will help you:
1. Understand when to use local vs global search
2. Execute queries and analyze results
3. Compare with traditional RAG results

Time: ~1 hour
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# =============================================================================
# STEP 1: Setup Query Engine
# =============================================================================

async def setup_search_engines(project_dir: str = "./healthcare_graphrag"):
    """Set up GraphRAG search engines."""
    
    print("\n🔧 Setting up GraphRAG search engines...")
    
    try:
        import pandas as pd
        from graphrag.query.indexer_adapters import (
            read_indexer_entities,
            read_indexer_relationships,
            read_indexer_reports,
            read_indexer_text_units,
        )
        from graphrag.query.llm.oai.chat_openai import ChatOpenAI
        from graphrag.query.llm.oai.embedding import OpenAIEmbedding
        from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
        from graphrag.query.structured_search.local_search.search import LocalSearch
        from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
        from graphrag.query.structured_search.global_search.search import GlobalSearch
        from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
        from graphrag.vector_stores.lancedb import LanceDBVectorStore
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure graphrag is installed: pip install graphrag")
        return None, None
    
    # Find latest output
    output_dir = Path(project_dir) / "output"
    timestamps = [d for d in output_dir.iterdir() if d.is_dir()]
    latest = max(timestamps, key=lambda x: x.name)
    artifacts_dir = latest / "artifacts"
    
    print(f"   Using output from: {latest.name}")
    
    # Load data
    entities = read_indexer_entities(artifacts_dir, "create_final_entities.parquet")
    relationships = read_indexer_relationships(artifacts_dir, "create_final_relationships.parquet")
    reports = read_indexer_reports(artifacts_dir, "create_final_community_reports.parquet")
    text_units = read_indexer_text_units(artifacts_dir, "create_final_text_units.parquet")
    
    print(f"   Loaded: {len(entities)} entities, {len(relationships)} relationships")
    
    # Setup LLM
    api_key = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(
        api_key=api_key,
        model="gpt-4o-mini",
        max_retries=10,
    )
    
    # Setup embedding model
    embedder = OpenAIEmbedding(
        api_key=api_key,
        model="text-embedding-3-small",
        max_retries=10,
    )
    
    # Setup vector store for local search
    entity_description_embedding_store = LanceDBVectorStore(
        collection_name="entity_description_embeddings",
    )
    entity_description_embedding_store.connect(
        db_uri=str(artifacts_dir / "lancedb")
    )
    
    # Create Local Search engine
    local_context = LocalSearchMixedContext(
        entities=entities,
        entity_text_embeddings=entity_description_embedding_store,
        relationships=relationships,
        text_units=text_units,
        embedding_vectorstore_key=EntityVectorStoreKey.DESCRIPTION,
        text_embedder=embedder,
    )
    
    local_search = LocalSearch(
        llm=llm,
        context_builder=local_context,
        token_encoder=None,
        response_type="multiple paragraphs",
    )
    
    # Create Global Search engine
    global_context = GlobalCommunityContext(
        entities=entities,
        community_reports=reports,
    )
    
    global_search = GlobalSearch(
        llm=llm,
        context_builder=global_context,
        token_encoder=None,
        response_type="multiple paragraphs",
    )
    
    print("   ✅ Search engines ready!")
    
    return local_search, global_search


# =============================================================================
# STEP 2: Local Search Examples
# =============================================================================

async def demonstrate_local_search(local_search, queries: list):
    """Demonstrate local search with sample queries."""
    
    print("\n" + "=" * 70)
    print("🔍 LOCAL SEARCH DEMONSTRATIONS")
    print("=" * 70)
    print("""
    Local search is best for:
    • Specific entity-focused questions
    • "What is X?" or "How does X work?"
    • Questions about specific medications, conditions, etc.
    """)
    
    for query in queries:
        print(f"\n{'─' * 70}")
        print(f"❓ Query: {query}")
        print("─" * 70)
        
        try:
            result = await local_search.asearch(query)
            
            print(f"\n💡 Answer:\n{result.response}")
            
            # Show context used
            if hasattr(result, 'context_data') and result.context_data:
                print("\n📊 Context used:")
                if 'entities' in result.context_data:
                    entities_used = result.context_data['entities']
                    if entities_used:
                        print(f"   Entities: {len(entities_used)} referenced")
                if 'relationships' in result.context_data:
                    rels_used = result.context_data['relationships']
                    if rels_used:
                        print(f"   Relationships: {len(rels_used)} referenced")
                        
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        input("\nPress Enter for next query...")


# =============================================================================
# STEP 3: Global Search Examples  
# =============================================================================

async def demonstrate_global_search(global_search, queries: list):
    """Demonstrate global search with sample queries."""
    
    print("\n" + "=" * 70)
    print("🌐 GLOBAL SEARCH DEMONSTRATIONS")
    print("=" * 70)
    print("""
    Global search is best for:
    • Broad, thematic questions
    • "What are the main themes in...?"
    • Questions requiring synthesis across many entities
    • Summary-type questions
    """)
    
    for query in queries:
        print(f"\n{'─' * 70}")
        print(f"❓ Query: {query}")
        print("─" * 70)
        
        try:
            result = await global_search.asearch(query)
            
            print(f"\n💡 Answer:\n{result.response}")
            
            # Show communities referenced
            if hasattr(result, 'context_data') and result.context_data:
                print("\n📊 Communities referenced:")
                if 'reports' in result.context_data:
                    reports = result.context_data['reports']
                    for report in reports[:3]:
                        if isinstance(report, dict):
                            title = report.get('title', 'Unknown')
                            print(f"   • {title}")
                            
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        input("\nPress Enter for next query...")


# =============================================================================
# STEP 4: Comparison - Same Query, Different Strategies
# =============================================================================

async def compare_search_strategies(local_search, global_search):
    """Compare local and global search on the same queries."""
    
    print("\n" + "=" * 70)
    print("⚖️ COMPARING LOCAL vs GLOBAL SEARCH")
    print("=" * 70)
    
    comparison_queries = [
        {
            "query": "What medications treat Type 2 Diabetes?",
            "expected_winner": "local",
            "reason": "Specific entity lookup"
        },
        {
            "query": "What are the main considerations in managing patients with multiple cardiovascular conditions?",
            "expected_winner": "global",
            "reason": "Requires synthesis across themes"
        },
        {
            "query": "What is the relationship between diabetes and kidney disease?",
            "expected_winner": "local",
            "reason": "Relationship between specific entities"
        },
    ]
    
    for item in comparison_queries:
        query = item["query"]
        
        print(f"\n{'═' * 70}")
        print(f"❓ Query: {query}")
        print(f"   Expected better: {item['expected_winner'].upper()} ({item['reason']})")
        print("═" * 70)
        
        # Local search
        print("\n🔍 LOCAL SEARCH:")
        try:
            local_result = await local_search.asearch(query)
            print(f"   {local_result.response[:500]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        # Global search
        print("\n🌐 GLOBAL SEARCH:")
        try:
            global_result = await global_search.asearch(query)
            print(f"   {global_result.response[:500]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print(f"\n🤔 Which answer was better for this query type?")
        input("Press Enter to continue...")


# =============================================================================
# STEP 5: Healthcare-Specific Queries
# =============================================================================

async def healthcare_queries(local_search, global_search):
    """Test with real healthcare clinical questions."""
    
    print("\n" + "=" * 70)
    print("🏥 HEALTHCARE CLINICAL QUERIES")
    print("=" * 70)
    
    clinical_queries = [
        # Local search queries
        {
            "query": "What is the first-line treatment for newly diagnosed Type 2 Diabetes?",
            "search_type": "local"
        },
        {
            "query": "What monitoring is required for patients on ACE inhibitors?",
            "search_type": "local"
        },
        {
            "query": "What medications are contraindicated in severe kidney disease?",
            "search_type": "local"
        },
        # Global search queries
        {
            "query": "Summarize the key principles of heart failure management.",
            "search_type": "global"
        },
        {
            "query": "What are the common themes in managing patients with diabetes and cardiovascular disease?",
            "search_type": "global"
        },
        # Complex multi-hop query (best with local)
        {
            "query": "For a patient with diabetes, heart failure, and CKD with eGFR of 35, which single medication class would provide benefit for all three conditions?",
            "search_type": "local"
        },
    ]
    
    for item in clinical_queries:
        query = item["query"]
        search_type = item["search_type"]
        
        print(f"\n{'─' * 70}")
        print(f"❓ Query: {query}")
        print(f"   Search type: {search_type.upper()}")
        print("─" * 70)
        
        try:
            if search_type == "local":
                result = await local_search.asearch(query)
            else:
                result = await global_search.asearch(query)
            
            print(f"\n💡 Answer:\n{result.response}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        input("\nPress Enter for next query...")


# =============================================================================
# MAIN
# =============================================================================

async def main():
    print("=" * 70)
    print("Exercise 6.1: Local and Global Search with GraphRAG")
    print("=" * 70)
    
    # Setup
    local_search, global_search = await setup_search_engines()
    
    if local_search is None or global_search is None:
        print("\n❌ Failed to set up search engines. Check your installation and indexed data.")
        return
    
    # Menu
    while True:
        print("\n" + "=" * 70)
        print("📚 EXERCISE OPTIONS:")
        print("=" * 70)
        print("""
    1. Local Search Demo (entity-focused queries)
    2. Global Search Demo (thematic queries)
    3. Compare Local vs Global on same queries
    4. Healthcare Clinical Queries
    5. Custom Query (choose your own)
    6. Exit
        """)
        
        choice = input("Select option (1-6): ").strip()
        
        if choice == "1":
            queries = [
                "What is Metformin used for?",
                "What are the side effects of SGLT2 inhibitors?",
                "How do ACE inhibitors help in heart failure?",
            ]
            await demonstrate_local_search(local_search, queries)
            
        elif choice == "2":
            queries = [
                "What are the main themes in diabetes management?",
                "Summarize the key drug interactions in cardiovascular medicine.",
                "What patterns exist across treatment guidelines?",
            ]
            await demonstrate_global_search(global_search, queries)
            
        elif choice == "3":
            await compare_search_strategies(local_search, global_search)
            
        elif choice == "4":
            await healthcare_queries(local_search, global_search)
            
        elif choice == "5":
            query = input("\nEnter your query: ")
            search_type = input("Search type (local/global): ").lower()
            
            print(f"\n{'─' * 70}")
            try:
                if search_type == "global":
                    result = await global_search.asearch(query)
                else:
                    result = await local_search.asearch(query)
                print(f"\n💡 Answer:\n{result.response}")
            except Exception as e:
                print(f"❌ Error: {e}")
            
        elif choice == "6":
            break
        else:
            print("Invalid option. Please try again.")
    
    print("\n" + "=" * 70)
    print("🎯 KEY TAKEAWAYS:")
    print("=" * 70)
    print("""
    1. LOCAL SEARCH:
       - Best for specific, entity-focused questions
       - Uses entity embeddings + graph traversal
       - Gets detailed, precise answers
       - Example: "What treats diabetes?"
    
    2. GLOBAL SEARCH:
       - Best for broad, thematic questions
       - Uses community summaries (map-reduce)
       - Synthesizes information across the corpus
       - Example: "What are the key themes in heart failure management?"
    
    3. HEALTHCARE APPLICATION:
       - Clinical lookup → Local search
       - Treatment summaries → Global search
       - Drug interactions → Local search
       - Guidelines overview → Global search
    
    Next: Exercise 7.1 - Custom Entity Extraction for Healthcare
    """)


if __name__ == "__main__":
    asyncio.run(main())
