# routes/chatbot.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.translate_service import translate_text, detect_language
from firebase_config import db
import httpx
import os

router = APIRouter()

# ── Request/Response models ─────────────────────────────
class ChatRequest(BaseModel):
    user_id : str         # unique farmer ID
    message : str         # what the farmer typed or said
    language: str = "english"

class ChatResponse(BaseModel):
    reply   : str
    language: str

# ── System prompt — tells the AI how to behave ──────────
KISAN_SYSTEM_PROMPT = """
You are KisanMitra, a helpful farming assistant for Indian farmers.
You ONLY answer questions about:
- Crop diseases and treatments
- Farming techniques and best practices
- Crop prices and market advice
- Weather and irrigation guidance
- Government farming schemes (PM-KISAN, Kisan Credit Card, etc.)

Keep answers SHORT (2-3 sentences). Use simple words.
If the question is not about farming, politely redirect.
Always be encouraging and respectful to farmers.
"""

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Endpoint: POST /chat
    Receives farmer's message → replies with farming advice.
    Maintains conversation history per farmer using Firestore.

    ELI5: Like a knowledgeable farming uncle who remembers
    your previous questions and always gives practical advice.
    """

    # Load conversation history from Firestore
    chat_ref  = db.collection("chats").document(request.user_id)
    chat_doc  = chat_ref.get()
    history   = chat_doc.to_dict().get("history", []) if chat_doc.exists else []

    # If farmer types in their local language, translate to English for the AI
    detected_lang = detect_language(request.message)
    english_message = request.message
    if detected_lang != "en":
        english_message = translate_text(request.message, "english")

    # Add farmer's message to history
    history.append({"role": "user", "content": english_message})

    # Keep only last 10 messages to avoid token limits
    if len(history) > 10:
        history = history[-10:]

    # Call Claude API (or swap with Gemini if you prefer)
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key"        : os.getenv("ANTHROPIC_API_KEY"),
                "anthropic-version": "2023-06-01",
                "content-type"     : "application/json",
            },
            json={
                "model"      : "claude-opus-4-6",
                "max_tokens" : 300,
                "system"     : KISAN_SYSTEM_PROMPT,
                "messages"   : history,
            },
            timeout=30.0
        )

    if response.status_code != 200:
        raise HTTPException(status_code=500, detail="AI service unavailable")

    ai_reply = response.json()["content"][0]["text"]

    # Save updated history to Firestore
    history.append({"role": "assistant", "content": ai_reply})
    chat_ref.set({"history": history})

    # Translate reply back to farmer's language
    final_reply = ai_reply
    if request.language.lower() != "english":
        final_reply = translate_text(ai_reply, request.language)

    return ChatResponse(reply=final_reply, language=request.language)