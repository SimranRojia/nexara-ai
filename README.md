# AI Job Companion

An AI-powered full-stack platform that helps users discover jobs, manage applications, and receive intelligent career assistance.

## Features

* AI-powered job recommendations
* Job discovery and tracking
* Resume analysis and assistance
* Authentication and user management
* Automated job search workflows
* REST API backend services
* Responsive user interface
* RAG chat assistant grounded in your own resume and saved jobs

## Tech Stack

### Frontend

* React
* JavaScript
* Tailwind CSS
* Vite

### Backend

* Python
* FastAPI
* MongoDB
* Google Gemini or Anthropic Claude (set `AI_PROVIDER` in `backend/.env`)
* Uvicorn
* Pydantic
* fastembed (local embeddings for RAG)

## Project Structure

```text
NEXARA
├── frontend/
├── backend/
├── README.md
└── .gitignore
```

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Nexara.git
cd Nexara
```

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend calls `http://localhost:8000/api` by default. For a deployed backend, set
`VITE_API_URL` (including the `/api` suffix) when building the frontend.

Frontend will run on:

```text
http://localhost:8080
```

## Backend Setup

Create and activate a virtual environment:

```bash
cd backend

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the backend server:

```bash
uvicorn app.main:app --reload
```

Backend API will run on:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

## Environment Variables

Copy `backend/.env.example` to `backend/.env` and fill in the values. Do not commit `.env`.

## How the RAG Chat Works

1. **Index** – after a resume upload or job discovery, the resume (in overlapping chunks) and
   saved jobs are embedded locally and stored in the `rag_chunks` MongoDB collection. Each chat
   message also picks up anything new; unchanged content is never re-embedded.
2. **Retrieve** – the question is embedded with the same model and compared, by cosine
   similarity, against that user's chunks only.
3. **Generate** – the best resume chunks and jobs are added to the AI's prompt, and the chat
   shows what the answer was based on.

The code is in `backend/app/services/rag_service.py`. The embedding model (~90 MB) is downloaded
from Hugging Face on first use, needs no API key, and uses roughly 300 MB of RAM.

Run the tests (from `backend/`):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Credits

Based on [hackerriddhi/Nexara](https://github.com/hackerriddhi/Nexara).

## Available Features

* User Authentication
* Job Search Automation
* Resume Processing
* AI Career Assistance
* Job Tracking Dashboard
* Backend API Integration

## Future Enhancements

* Advanced Resume Scoring
* Interview Preparation Tools
* Personalized Career Roadmaps
* Job Match Scoring
* Analytics Dashboard

## Development

### Frontend

```bash
cd frontend
npm run dev
```

### Backend

```bash
cd backend
uvicorn app.main:app --reload
```

