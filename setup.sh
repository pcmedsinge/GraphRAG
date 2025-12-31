#!/bin/bash
# Quick setup script for Graph RAG Learning Path

echo "🏥 Graph RAG Healthcare Learning Path - Setup"
echo "=============================================="
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "📌 Python version: $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "   ✅ Virtual environment created"
else
    echo "   ✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip -q

# Install requirements
echo "📦 Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt -q

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "   ⚠️  Please edit .env and add your OPENAI_API_KEY"
else
    echo "   ✅ .env file already exists"
fi

# Verify installation
echo ""
echo "🔍 Verifying installation..."
python3 -c "
import sys
print(f'   Python: {sys.version_info.major}.{sys.version_info.minor}')

try:
    import openai
    print('   ✅ openai')
except ImportError:
    print('   ❌ openai')

try:
    import graphrag
    print('   ✅ graphrag')
except ImportError:
    print('   ❌ graphrag')

try:
    import chromadb
    print('   ✅ chromadb')
except ImportError:
    print('   ❌ chromadb')

try:
    import pandas
    print('   ✅ pandas')
except ImportError:
    print('   ❌ pandas')

try:
    import networkx
    print('   ✅ networkx')
except ImportError:
    print('   ❌ networkx')
"

echo ""
echo "=============================================="
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your OPENAI_API_KEY"
echo "2. Activate the environment: source venv/bin/activate"
echo "3. Start learning: cd phase1_foundations && python exercise_1_1_traditional_rag.py"
echo ""
echo "Happy learning! 🚀"
