# ImageSearch Solver

A modern localhost web app (Glassmorphism, smooth Dark/Light mode) for solving homework problems from images using two separate backend-configured API keys via `.env`:
- **Nick 1 (`OCR_*`):** Extracts text and Math/Physics/Chemistry LaTeX formulas (default: `gemini-3.5-flash-lite`).
- **Nick 2 (`SOLVER_*`):** Auto-detects the subject and returns a concise, clear solution with LaTeX formatting (default: `gemini-4-hydrogen`).

## Setup (`.env`)

Edit `/home/cpp/imagesearch/.env` (see `.env.example` for all supported providers: `gemini`, `openai`, `anthropic`, `groq`, `openrouter`, `ocrspace`, `custom_openai`):

```env
HOST=127.0.0.1
PORT=8080

OCR_PROVIDER=gemini
OCR_API_KEY=your_nick1_key_here
OCR_MODEL=gemini-3.5-flash-lite

SOLVER_PROVIDER=gemini
SOLVER_API_KEY=your_nick2_key_here
SOLVER_MODEL=gemini-4-hydrogen
```

## Run on Localhost

```bash
cd /home/cpp/imagesearch
python3 server.py
```

Open `http://127.0.0.1:8080` in your browser.
