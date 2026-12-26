# backend/app/core/ai.py
import re
from pydantic import ValidationError

from app.core import llm
from app.core.prompts import (
    get_ats_optimization_prompt,
    get_profile_extraction_prompt,
    get_match_explanation_prompt,
)
from app.models.profile import ProfileCreate

class AIService:
    async def extract_profile_from_text(self, resume_text: str, max_retries: int = 3) -> ProfileCreate:
        system_prompt, user_prompt = get_profile_extraction_prompt(resume_text)
        for attempt in range(max_retries):
            try:
                text = await llm.generate([{"role": "user", "content": user_prompt}], system=system_prompt, max_tokens=8192)
                # Tolerate a ```json fence or commentary around the object
                match = re.search(r'\{.*\}', text, re.DOTALL)
                return ProfileCreate.model_validate_json(match.group(0) if match else text)
            except llm.AIError:
                raise  # Retrying would only use up more of the quota
            except (ValidationError, ValueError, IndexError) as e:
                print(f"Validation failed on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise ConnectionError("AI service failed to produce valid profile data.")
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
                if attempt == max_retries - 1:
                    raise

    async def optimize_resume_for_job(self, original_resume_text: str, job_description: str, custom_instructions: str = None) -> str:
        system_prompt, user_prompt = get_ats_optimization_prompt(original_resume_text, job_description, custom_instructions)
        text = await llm.generate([{"role": "user", "content": user_prompt}], system=system_prompt, max_tokens=16000)
        match = re.search(r'<optimized_resume>(.*?)</optimized_resume>', text, re.DOTALL)
        return match.group(1).strip() if match else text.strip()

    async def generate_match_explanation(self, profile_summary: str, profile_skills: list, job_title: str, job_description: str) -> str:
        """
        Generates the 'Why you're a good match' explanation.
        """
        system_prompt, user_prompt = get_match_explanation_prompt(profile_summary, profile_skills, job_title, job_description)
        return await llm.generate([{"role": "user", "content": user_prompt}], system=system_prompt, max_tokens=4096)

ai_service = AIService()
