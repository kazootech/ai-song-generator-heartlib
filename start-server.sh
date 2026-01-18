#!/bin/bash
# Start the HeartMuLa Music Generation Server

echo "🎵 Starting HeartMuLa Music Generation Server..."
echo ""

# Check if we're in the right directory
if [ ! -f "server.py" ]; then
    echo "❌ Error: server.py not found. Run this script from project.ai-song-generator/"
    exit 1
fi

# Check if heartlib is installed
if ! python -c "from heartlib import HeartMuLaGenPipeline" 2>/dev/null; then
    echo "⚠️  heartlib not found. Installing in development mode..."
    pip install -e .
fi

# Check for server dependencies
if ! python -c "import fastapi, uvicorn" 2>/dev/null; then
    echo "📦 Installing server dependencies..."
    pip install -r server_requirements.txt
fi

# Set default model path if not set
export MODEL_PATH="${MODEL_PATH:-./ckpt}"
export MODEL_VERSION="${MODEL_VERSION:-3B}"
export SERVER_PORT="${SERVER_PORT:-8000}"

echo ""
echo "Configuration:"
echo "  MODEL_PATH:    $MODEL_PATH"
echo "  MODEL_VERSION: $MODEL_VERSION"
echo "  SERVER_PORT:   $SERVER_PORT"
echo ""

# Start the server
python server.py
