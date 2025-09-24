import os
import openai
from typing import List

OPENAI_API_KEY = os.getenv("API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

def generate_answer(question: str, contexts: List[str]) -> str:
    prompt = "You are an assistant that answers questions about tender documents. Use the provided context and be concise.\n\n"
    for i, ctx in enumerate(contexts, 1):
        prompt += f"Context {i}:\n{ctx}\n---\n"
    prompt += f"Question: {question}\n\nAnswer:"
    # Using Completion for compatibility; replace with chat completions if desired
    try:
        resp = openai.Completion.create(
            model=OPENAI_MODEL,
            prompt=prompt,
            max_tokens=512,
            temperature=0.0,
        )
        return resp.choices[0].text.strip()
    except Exception as e:
        return f"[LLM error: {e}]" 
