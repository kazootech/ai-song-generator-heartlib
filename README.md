# HeartMuLa Music Generation Server

FastAPI server that wraps the HeartMuLa pipeline for AI music generation. This server is used by `project.ai-song-generator-web` to generate music from lyrics and style tags.

## 🎵 What This Does

This server loads the HeartMuLa model and exposes a REST API for:
- Generating music from lyrics and style tags
- Tracking job progress
- Returning generated audio files

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **PyTorch 2.0+**
- **Mac with Apple Silicon (MPS)** or **NVIDIA GPU** (recommended) or CPU (very slow)
- At least **16GB RAM** (32GB recommended)
- **10GB disk space** for model checkpoints

### 1. Install Dependencies

```bash
# Install the HeartMuLa library in development mode
pip install -e .

# Install server dependencies
pip install -r server_requirements.txt
```

### 2. Download Model Checkpoints

The model checkpoints should already be in the `ckpt/` directory. If not:

```bash
# From Hugging Face
huggingface-cli download --local-dir './ckpt' 'HeartMuLa/HeartMuLaGen'
huggingface-cli download --local-dir './ckpt/HeartMuLa-oss-3B' 'HeartMuLa/HeartMuLa-oss-3B'
huggingface-cli download --local-dir './ckpt/HeartCodec-oss' 'HeartMuLa/HeartCodec-oss'
```

### 3. Start the Server

```bash
# Option 1: Using the startup script (recommended)
./start-server.sh

# Option 2: Direct Python command
python server.py
```

The server will start on **http://localhost:8000**

## 📝 Environment Variables

Create a `.env` file in this directory (optional, defaults work for most cases):

```bash
# Model configuration
MODEL_PATH=./ckpt              # Path to model checkpoints
MODEL_VERSION=3B               # Model version (3B or 7B)

# Server configuration
SERVER_PORT=8000               # Port to run the server on
HOST=0.0.0.0                   # Host to bind to

# Generation defaults
MAX_AUDIO_LENGTH_MS=120000     # Max audio length (2 minutes)
DEFAULT_TEMPERATURE=1.0        # Sampling temperature
DEFAULT_TOPK=50                # Top-k sampling
DEFAULT_CFG_SCALE=1.5          # Classifier-free guidance scale
```

## 🔧 API Endpoints

### Health Check
```bash
GET /health
```

Returns model status and device information.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "mps"
}
```

### Start Music Generation
```bash
POST /generate
Content-Type: application/json

{
  "lyrics": "[Verse]\nYour lyrics here...\n\n[Chorus]\nChorus lyrics...",
  "tags": "pop,happy,piano",
  "max_audio_length_ms": 120000,
  "temperature": 1.0,
  "topk": 50,
  "cfg_scale": 1.5
}
```

**Response:**
```json
{
  "job_id": "uuid-here",
  "status": "pending"
}
```

### Get Job Status
```bash
GET /jobs/{job_id}
```

**Response:**
```json
{
  "job_id": "uuid-here",
  "status": "completed",
  "progress_percent": 100,
  "current_step": "done"
}
```

### Download Generated Audio
```bash
GET /download/{job_id}
```

Returns the MP3 audio file.

### Cancel Job
```bash
POST /cancel/{job_id}
```

## 🎨 Lyrics Format

Structure your lyrics with section tags:

```
[Intro]

[Verse]
Your verse lyrics here
Line by line

[Prechorus]
Building up...

[Chorus]
Catchy chorus part
Repeat this part

[Bridge]
Different melody here

[Outro]
Ending...
```

## 🏷️ Style Tags

Combine tags to control the music style:

**Instruments:** piano, guitar, drums, violin, saxophone, synthesizer, orchestra

**Genres:** pop, rock, jazz, classical, electronic, folk, hip-hop, country

**Moods:** happy, sad, romantic, energetic, calm, dramatic, uplifting

**Occasions:** child-friendly, wedding, birthday, workout, study, party

Example: `pop,happy,piano,child-friendly`

## 🖥️ Hardware Requirements

### Recommended Setup
- **Apple Silicon (M1/M2/M3)** with 16GB+ RAM
- **NVIDIA GPU** with 16GB+ VRAM
- Generation time: ~RTF 1.0 (4 min song = 4 min generation)

### Minimum Setup
- **CPU only** (Intel/AMD)
- 16GB+ RAM
- Generation time: ~RTF 5-10x (4 min song = 20-40 min)

## 🐛 Troubleshooting

### Model Not Loading
```bash
# Check if checkpoints exist
ls -lh ckpt/

# Reinstall dependencies
pip install --upgrade torch torchaudio transformers
```

### Out of Memory
- Reduce `max_audio_length_ms` to 60000 (1 minute)
- Close other applications
- Use CPU instead of GPU if GPU memory is insufficient

### Server Won't Start
```bash
# Check if port 8000 is already in use
lsof -i :8000

# Use a different port
export SERVER_PORT=8001
python server.py
```

## 📦 Generated Files

Audio files are saved in `generated/` directory:
- Format: MP3
- Naming: `{job_id}.mp3`
- Automatic cleanup: Files older than 24 hours are removed

## 🔗 Integration

This server is designed to work with `project.ai-song-generator-web`:

1. Start this server first: `./start-server.sh`
2. Then start the web app in the other project
3. The web app connects via `http://localhost:8000`

## 📄 License

The HeartMuLa model is licensed under **CC BY-NC 4.0** (non-commercial use only).

Server wrapper code: Proprietary - Kazoo Education

## 🔗 Original HeartMuLa Project

This is a fork/wrapper of the original HeartMuLa project:
- Paper: https://arxiv.org/pdf/2601.10547
- Demo: https://heartmula.github.io/
- Hugging Face: https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B
