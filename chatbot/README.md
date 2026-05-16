# LMS API RAG Chatbot Backend

A production-ready, local RAG (Retrieval Augmented Generation) backend that fetches live data from an LMS REST API. Built with FastAPI, Ollama, and ChromaDB, optimized for CPU-only environments.

## Features
- **Live Data**: Fetches fresh data from the LMS API on every chat request.
- **Privacy First**: LLM processing runs on your machine.
- **CPU Optimized**: Uses quantized models for smooth performance.
- **Zero Cost**: No OpenAI API keys or paid subscriptions required.

---

## Prerequisites

1. **Install Ollama**
   Download and install from [ollama.com](https://ollama.com/).

2. **Pull Local Models**
   Open your terminal and run:
   ```bash
   ollama pull gemma3:1b
   ollama pull nomic-embed-text
   ```

3. **Install Python 3.10+**

---

## Installation & Setup

1. **Clone or download this repository.**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment:**
   Edit `.env` and set your `LMS_BASE_URL`:
   ```env
   LMS_BASE_URL=https://your-domain.com/api/v1/public
   ```

---

## Running the Server

Start the FastAPI backend:
```bash
uvicorn main:app --reload
```
The server will be available at `http://localhost:8000`.

---

## API Documentation

### 1. Health Check
Verify if Ollama and the LMS API are reachable.
```bash
curl http://localhost:8000/health
```

### 2. Chat (Q&A)
Ask questions based on live LMS data. On each request, the chatbot fetches fresh data from the API.
```bash
curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "What courses are available?"}'
```

---

## Troubleshooting

- **"LMS API returned no data"**: Ensure the `LMS_BASE_URL` in `.env` is correct and accessible without authentication.
- **Slow Responses**: CPU inference takes time. 8th Gen i7 usually takes 10-30 seconds depending on the prompt size.
- **Missing Models**: If `/health` says models are missing, run the `ollama pull` commands listed above.
