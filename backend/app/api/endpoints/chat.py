"""
Chat API endpoint - Clawd AI Assistant
Uses Claude plus retrieval (RAG) over the user's resume and saved jobs
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Literal, Optional, List
import anthropic
import os

from app.core.ai import get_response_text
from app.core.auth import get_current_user
from app.core.config import settings
from app.core.db import get_database
from app.models.user import User
from app.services.rag_service import RagService, RetrievedChunk, format_context

router = APIRouter(tags=["chat"])

# Initialize Claude client
CLAUDE_API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    job_context: Optional[dict] = None  # Current job details
    conversation_history: Optional[List[ChatMessage]] = []

class ChatResponse(BaseModel):
    response: str
    suggested_prompts: List[str]
    sources: List[str] = []  # What the answer was grounded on

# Suggested prompts based on context
JOB_PROMPTS = [
    "Why is this job a good fit for me?",
    "Give me resume tips for this job",
    "Generate a custom resume tailored to this job",
    "Show me connections for potential referral",
    "Write a cover letter for this job",
    "What skills should I highlight?",
    "How can I improve my match score?",
]

GENERAL_PROMPTS = [
    "Adjust my job search preferences",
    "Find top matching jobs",
    "Help me prepare for interviews",
    "Review my resume",
]

def get_system_prompt(job_context: Optional[dict] = None) -> str:
    """Generate system prompt with job context"""
    base_prompt = """You are Clawd, an AI career assistant. You help users with:
- Job search and matching
- Resume optimization
- Interview preparation
- Career advice

Be helpful, concise, and actionable. Use emojis sparingly to be friendly.
When discussing specific jobs, provide concrete, tailored advice.
"""
    
    if job_context:
        job_info = f"""
CURRENT JOB CONTEXT:
- Title: {job_context.get('job_title', 'N/A')}
- Company: {job_context.get('company_name', 'N/A')}
- Location: {job_context.get('location', 'N/A')}
- Match Score: {job_context.get('match_score', 'N/A')}%
- Description: {(job_context.get('job_description') or 'N/A')[:1000]}
- Source: {job_context.get('source', 'N/A')}

The user is currently viewing this job. Provide advice specific to this role.
"""
        return base_prompt + job_info
    
    return base_prompt

async def retrieve_context(
    db: AsyncIOMotorDatabase, user_id: str, request: ChatRequest
) -> List[RetrievedChunk]:
    """Retrieval is an enhancement: if it fails, chat still answers without it."""
    try:
        rag = RagService(db)
        await rag.sync_user_index(user_id)
        return await rag.retrieve(user_id, request.message, current_job=request.job_context)
    except Exception as e:
        print(f"⚠️ RAG retrieval failed, answering without context: {e}")
        return []

@router.post("/", response_model=ChatResponse)
async def chat_with_clawd(
    request: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    """Chat with Clawd, grounded in the user's resume and saved jobs"""
    
    if not CLAUDE_API_KEY:
        raise HTTPException(
            status_code=500, 
            detail="Claude API key not configured. Add ANTHROPIC_API_KEY to .env"
        )
    
    chunks = await retrieve_context(db, str(current_user.id), request)
    
    messages = [
        {"role": msg.role, "content": msg.content}
        for msg in request.conversation_history or []
    ]
    # The UI opens with an assistant greeting, but the API needs a user message first
    while messages and messages[0]["role"] == "assistant":
        messages.pop(0)
    messages.append({"role": "user", "content": request.message})
    
    try:
        async with anthropic.AsyncAnthropic(api_key=CLAUDE_API_KEY) as client:
            response = await client.messages.create(
                model=settings.CLAUDE_MODEL,
                max_tokens=8192,
                system=get_system_prompt(request.job_context) + format_context(chunks),
                messages=messages
            )
    except anthropic.APIError as e:
        raise HTTPException(status_code=500, detail=f"Claude API error: {str(e)}")
    
    if response.stop_reason == "refusal":
        response_text = "Sorry, I can't help with that one. Try rephrasing your question."
        chunks = []
    else:
        response_text = get_response_text(response)
    
    return ChatResponse(
        response=response_text,
        suggested_prompts=JOB_PROMPTS[:5] if request.job_context else GENERAL_PROMPTS,
        sources=list(dict.fromkeys(chunk.title for chunk in chunks)),
    )


@router.post("/generate-resume")
async def generate_resume_for_job(job_id: str, user_resume: str):
    """Generate a tailored resume for a specific job"""
    
    if not CLAUDE_API_KEY:
        raise HTTPException(status_code=500, detail="Claude API key not configured")
    
    # This would fetch job from DB and generate tailored resume
    # For now, return placeholder
    return {"message": "Resume generation endpoint - to be implemented with job service"}


@router.post("/cover-letter")
async def generate_cover_letter(job_id: str):
    """Generate a cover letter for a specific job"""
    
    if not CLAUDE_API_KEY:
        raise HTTPException(status_code=500, detail="Claude API key not configured")
    
    return {"message": "Cover letter generation endpoint - to be implemented"}
