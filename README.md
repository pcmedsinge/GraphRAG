# 🏥 Graph RAG Healthcare Knowledge Base

## Quick Start Guide

Welcome to your Graph RAG learning journey! This guide will help you get started quickly.

### Step 1: Environment Setup

```bash
# Navigate to the project directory
cd /home/linuxdev1/PracticeApps/GraphRAG

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure API Keys

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
nano .env  # or use any text editor
```

Your `.env` file should look like:
```
OPENAI_API_KEY=sk-your-actual-api-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### Step 3: Follow the Learning Path

The learning path is organized into phases:

#### Phase 1: Foundations (Days 1-3)
Start here to understand the concepts.

```bash
# Run exercises in order
cd phase1_foundations
python exercise_1_1_traditional_rag.py
python exercise_1_2_limitations.py
python exercise_2_1_simple_graph.py
python exercise_3_1_architecture.py
```

#### Phase 2: Microsoft GraphRAG (Days 4-8)
Hands-on with the actual GraphRAG library.

```bash
cd ../phase2_graphrag
python exercise_4_1_setup.py    # Creates and indexes healthcare docs
python exercise_5_1_explore_output.py  # Explore what was created
python exercise_6_1_query.py    # Query the knowledge graph
```

### Estimated Costs

Using GPT-4o-mini and text-embedding-3-small:
- **Indexing**: ~$0.50 - $2.00 for the sample healthcare documents
- **Queries**: ~$0.01 - $0.05 per query

### Learning Timeline

| Phase | Duration | Focus |
|-------|----------|-------|
| Phase 1 | Days 1-3 | Concepts & Foundations |
| Phase 2 | Days 4-8 | Microsoft GraphRAG |
| Phase 3 | Days 9-14 | Building Blocks |
| Phase 4 | Days 15-21 | Final Project |

### Helpful Commands

```bash
# Check Python version (need 3.10+)
python --version

# Verify graphrag installation
python -c "import graphrag; print('GraphRAG installed!')"

# Run GraphRAG indexing manually
cd phase2_graphrag/healthcare_graphrag
python -m graphrag.index --root .

# Query GraphRAG manually
python -m graphrag.query --root . --method local "What treats diabetes?"
python -m graphrag.query --root . --method global "Summarize heart failure treatment"
```

### Troubleshooting

1. **Import errors**: Make sure you've activated the virtual environment and installed requirements
2. **API key errors**: Verify your `.env` file has the correct key
3. **Indexing fails**: Check you have enough API credits and the key is valid
4. **Out of memory**: Reduce `concurrent_requests` in settings.yaml

### Resources

- [Microsoft GraphRAG GitHub](https://github.com/microsoft/graphrag)
- [GraphRAG Paper](https://arxiv.org/abs/2404.16130)
- [Learning Plan](./LEARNING_PLAN.md)

### Support

If you get stuck on any exercise, the code includes detailed comments explaining each step. Read through the exercise file completely before running it.

---

Happy Learning! 🚀
