import logging
import time
from collections import defaultdict
from typing import Optional, List, Dict, Any
import threading
import re
from fastapi import APIRouter, HTTPException, Request, status, Depends, Form
from pydantic import BaseModel, Field, ValidationError
from chatbot.config import config
from chatbot.services.lms_service import lms_service
from chatbot.services.embeddings import embedding_service
from chatbot.services.retriever import retriever
from chatbot.services.prompt_builder import prompt_builder
from chatbot.services.ollama_service import ollama_service

router = APIRouter(tags=["Chat"])
logger = logging.getLogger(__name__)

# In-memory session store
# Structure: { session_id: { "history": [...], "last_active": timestamp } }
SESSION_MEMORY: dict = defaultdict(lambda: {"history": [], "last_active": 0})
SESSION_LOCK = threading.Lock()
SESSION_TTL_SECONDS = 1800  # 30 minutes of inactivity clears memory

def get_session(session_id: str) -> list:
    with SESSION_LOCK:
        session = SESSION_MEMORY[session_id]
        # Auto-expire old sessions
        if time.time() - session["last_active"] > SESSION_TTL_SECONDS:
            session["history"] = []
        session["last_active"] = time.time()
        # Return a copy to avoid mutation outside lock
        return list(session["history"])

def update_session(session_id: str, user_msg: str, assistant_msg: str):
    with SESSION_LOCK:
        history = SESSION_MEMORY[session_id]["history"]
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg})
        # Keep only last 10 turns (20 messages) to avoid token overflow
        if len(history) > 20:
            SESSION_MEMORY[session_id]["history"] = history[-20:]
        SESSION_MEMORY[session_id]["last_active"] = time.time()

# ==============================================================
# GREETING & OUT-OF-SCOPE DETECTION
# ==============================================================

GREETING_RESPONSES = {
    ("hi", "hello", "hey", "hii", "helo", "aoa"): {
        "english": "Hello! 👋 How can I help you today?",
        "roman_urdu": "Hello! 👋 Mein aapki kya madad kar sakta hoon?",
        "urdu_script": "ہیلو! 👋 میں آپ کی کیا مدد کر سکتا ہوں؟"
    },
    ("assalamualaikum", "asalam", "salam", "assalam", "asalamoalikum", "assamalaikom", "assalamualikum"): {
        "english": "Walikum Assalam! 😊 How can I assist you today?",
        "roman_urdu": "Walikum Assalam! 😊 Mein aapki kya madad kar sakta hoon?",
        "urdu_script": "وعلیکم السلام! 😊 میں آپ کی کیا مدد کر سکتا ہوں؟"
    },
    ("how are you", "how is it going", "how r u", "how are u", "kaisa ho", "kaisa ho aap", "kaisa ho ap", "kaise ho", "kaise ho aap", "kaise ho ap", "kese ho", "kese ho aap", "kese ho ap", "theek ho", "theek ho aap", "theek ho ap", "kia hal", "kia haal", "kya hal", "kya haal"): {
        "english": "I am doing great, thank you for asking! 😊 How can I assist you today?",
        "roman_urdu": "Mein bilkul theek hoon, poochne ke liye shukriya! 😊 Mein aapki kya madad kar sakta hoon?",
        "urdu_script": "میں بالکل ٹھیک ہوں، پوچھنے کے لیے شکریہ! 😊 میں آپ کی کیا مدد کر سکتا ہوں؟"
    },
    ("good morning",): {
        "english": "Good morning! ☀️ How can I help you today?",
        "roman_urdu": "Subha bakhair! ☀️ Mein aapki kya madad kar sakta hoon?",
        "urdu_script": "صبح بخیر! ☀️ میں آپ کی کیا مدد کر سکتا ہوں؟"
    },
    ("good evening", "good afternoon", "good night"): {
        "english": "Good evening! 😊 How can I assist you?",
        "roman_urdu": "Shab bakhair! 😊 Mein aapki kya madad kar sakta hoon?",
        "urdu_script": "شب بخیر! 😊 میں آپ کی کیا مدد کر سکتا ہوں؟"
    },
    ("thanks", "thank you", "shukriya", "thankyou", "thx"): {
        "english": "You are welcome! 😊 Let me know if you need anything else.",
        "roman_urdu": "Khush aamdeed! 😊 Agar kuch aur chahye toh batayein.",
        "urdu_script": "خوش آمدید! 😊 اگر کچھ اور چاہیے تو بتائیں۔"
    },
    ("bye", "goodbye", "allah hafiz", "khuda hafiz", "tata"): {
        "english": "Goodbye! Allah Hafiz! 👋 Feel free to come back anytime.",
        "roman_urdu": "Allah Hafiz! 👋 Zaroorat parne par dobara rabta karein.",
        "urdu_script": "اللہ حافظ! 👋 ضرورت پڑنے پر دوبارہ رابطہ کریں۔"
    }
}


def detect_greeting(message: str, lang: str = "english") -> Optional[str]:
    """
    Checks if the message is a greeting.
    Returns the appropriate response string or None if not a greeting.
    """
    msg = message.lower().strip("?.! ")
    for keywords, responses in GREETING_RESPONSES.items():
        if any(kw in msg for kw in keywords):
            return responses.get(lang, responses["english"])
    return None


def detect_identity_query(message: str) -> Optional[str]:
    """
    Checks if the user is asking about the chatbot's identity.
    """
    msg = " ".join(message.lower().strip("?.! ").split())
    
    # Check for direct identity questions in English
    english_keywords = [
        "who are you", "who r u", "your name", "what is your name", 
        "tell me about yourself", "introduce yourself", "who you are",
        "describe yourself", "what are you"
    ]
    # Roman Urdu identity keywords
    roman_urdu_keywords = [
        "ap kon ho", "aap kaun hain", "tum kon ho", "tum kaun ho", 
        "ap kaun ho", "aap kon ho", "aap kon hain", "apka name", 
        "apka naam", "aapka naam", "aapka name", "ap kon hain",
        "tum kaun hain", "tum kon hain"
    ]
    # Urdu script identity keywords
    urdu_keywords = [
        "آپ کون ہو", "آپ کون ہیں", "تم کون ہو", "آپ کا نام", "اپنا تعارف"
    ]
    
    if any(kw in msg for kw in english_keywords):
        return "I am SATA, the official AI assistant for SATA LMS. I am here to help you learn everything about our platform! Is there anything specific you would like to know? 😊"
        
    if any(kw in msg for kw in roman_urdu_keywords):
        return "Mein SATA hoon, SATA LMS ka official AI assistant. Mein yahan aapki SATA LMS ke baare mein madad karne ke liye hoon! Kya aap platform ke baare mein kuch poochna chahte hain? 😊"
        
    if any(kw in msg for kw in urdu_keywords):
        return "میں ساٹا (SATA) ہوں، ساٹا ایل ایم ایس کا آفیشل اے آئی اسسٹنٹ۔ میں یہاں ساٹا ایل ایم ایس کے بارے میں آپ کی مدد کے لیے حاضر ہوں! کیا آپ کچھ پوچھنا چاہتے ہیں؟ 😊"
        
    return None


def detect_query_language(message: str) -> str:
    """
    Detects language of the message: urdu_script, roman_urdu, or english.
    """
    msg = message.lower().strip("?.! ")

    # 1. Urdu script detection
    if any(ord(char) >= 0x0600 and ord(char) <= 0x06FF for char in msg):
        return "urdu_script"

    # 2. Roman Urdu detection keywords
    roman_urdu_keywords = [
        "hai", "kaisa", "kya", "mein", "sirf", "he", "haan", "aaj", "ka", "ke", "baare", 
        "madad", "kar", "sakte", "sakta", "hoon", "poochna", "chahte", "hain", "mujhe",
        "maafi", "chahye", "chahiye", "baray", "baba", "kuch", "ap", "aap", "rha", "rhi"
    ]
    if any(re.search(rf"\b{kw}\b", msg) for kw in roman_urdu_keywords):
        return "roman_urdu"

    # 3. Default to English
    return "english"


def is_query_out_of_scope(message: str) -> bool:
    """
    Detects if the query is clearly not related to SATA LMS (weather, math, news, general knowledge).
    """
    msg = message.lower().strip("?.! ")

    # 1. Math patterns (e.g., 2+2, 100/5, etc.)
    if re.search(r'\b\d+\s*[\+\-\*\/]\s*\d+\b', msg):
        return True

    # Check language first to apply language-specific checks
    lang = detect_query_language(message)

    if lang == "urdu_script":
        # For Urdu script, if it does not mention SATA or LMS conceptually, treat as out-of-scope
        if not any(kw in msg for kw in ["sata", "lms", "ساٹا", "ایل ایم ایس", "ٹیم", "ممبر", "فیس", "حاضری"]):
            return True
        # Explicit Urdu script out-of-scope keywords
        urdu_out_of_scope = ["موسم", "بارش", "خبریں", "سیاست", "ریاضی", "حساب", "نوکری"]
        if any(kw in msg for kw in urdu_out_of_scope):
            return True
    else:
        # Explicit English/Roman Urdu out-of-scope keywords
        out_of_scope_keywords = [
            # Weather
            "weather", "mausam", "mosam", "rain", "temperature", "temp", "barish", "dhoop", "wind",
            # News / Politics
            "news", "khabar", "khabrein", "khabrain", "politics", "election",
            # Math words
            "math", "mathematics", "geometry", "algebra", "calculus", "calculator",
            # General Knowledge / Off-topic
            "president", "prime minister", "capital of", "population of", "distance between", "speed of light",
            "general knowledge", "joke", "make tea", "recipe", "song", "movie"
        ]
        if any(kw in msg for kw in out_of_scope_keywords):
            return True

    return False


# ==============================================================
# REQUEST MODELS
# ==============================================================

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's question or message.")
    session_id: Optional[str] = "default"
    history: Optional[List[ChatMessage]] = None

async def parse_chat_request(request: Request) -> ChatRequest:
    content_type = request.headers.get("content-type", "").lower()
    try:
        if "application/json" in content_type:
            data = await request.json()
            return ChatRequest(**data)
        else:
            form = await request.form()
            # Handle Form-data
            return ChatRequest(
                message=form.get("message", "").strip(),
                session_id=form.get("session_id", "default"),
                history=[]  # Complex objects like history aren't easily passed in form data
            )
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.errors()
        )
    except Exception as e:
        logger.error(f"Request parsing failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Invalid request format. Please provide valid JSON or Form-data with a 'message' field."
        )

@router.post("/sync", status_code=status.HTTP_200_OK)
async def sync_lms_data():
    """Manually refresh LMS data in the vector store."""
    try:
        lms_chunks = await lms_service.fetch_lms_chunks()
        if not lms_chunks:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
                detail="Failed to fetch data from LMS API. It might be down or returned no content."
            )
        
        embedding_service.clear_database()
        await embedding_service.add_text_chunks(lms_chunks)
        embedding_service.update_sync_time()
        return {"status": "success", "chunks_indexed": len(lms_chunks)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Sync failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Synchronization failed: {str(e)}")

@router.post("/chat")
async def chat(chat_req: ChatRequest = Depends(parse_chat_request)):
    """Main RAG endpoint supporting both JSON and Form-data with session memory."""
    user_message = chat_req.message.strip()
    session_id = chat_req.session_id
    passed_history = [msg.model_dump() for msg in chat_req.history] if chat_req.history else []

    # Final validation check
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="The 'message' field is required and cannot be empty."
        )
    
    # 1. Check if we have data or need a daily sync
    if embedding_service.get_count() == 0 or embedding_service.needs_sync():
        action = "Vector store empty" if embedding_service.get_count() == 0 else "Daily sync expired"
        logger.info(f"{action} during chat request. Attempting dynamic sync...")
        lms_chunks = await lms_service.fetch_lms_chunks()
        if lms_chunks:
            # If it's a daily sync, clear old data first
            if embedding_service.get_count() > 0:
                embedding_service.clear_database()
            await embedding_service.add_text_chunks(lms_chunks)
            embedding_service.update_sync_time()
    
    if embedding_service.get_count() == 0:
        raise HTTPException(status_code=503, detail="Knowledge base is unavailable. LMS API may be unreachable.")
    
    # Detect language early to use in fast-path rules
    lang = detect_query_language(user_message)
    
    # 2. Instant Greeting Detection (Zero Latency)
    greeting_reply = detect_greeting(user_message, lang)
    if greeting_reply:
        # Do NOT update session history to prevent polluting context with off-topic text
        return {
            "reply": greeting_reply,
            "session_id": session_id,
            "model_used": "rule-based",
            "context_count": 0
        }

    # 3. Instant Identity Detection (Zero Latency)
    identity_reply = detect_identity_query(user_message)
    if identity_reply:
        # Do NOT update session history to prevent polluting context with off-topic text
        return {
            "reply": identity_reply,
            "session_id": session_id,
            "model_used": "rule-based",
            "context_count": 0
        }

    # 4. Instant Out-of-Scope Rejection (Zero Latency & 100% Language Match)
    if is_query_out_of_scope(user_message):
        if lang == "roman_urdu":
            rejection = "Mujhe maafi chahiye, mein sirf SATA LMS ke baare mein madad kar sakta hoon. Kya aap SATA LMS ke baare mein kuch poochna chahte hain? 😊"
        elif lang == "urdu_script":
            rejection = "مجھے معاف کیجیے، میں صرف SATA LMS کے بارے میں مدد کر سکتا ہوں۔ کیا آپ SATA LMS کے بارے میں کچھ پوچھنا چاہتے ہیں؟ 😊"
        else:
            rejection = "I am sorry, I can only help you with SATA LMS related questions. Is there anything about SATA LMS you would like to know? 😊"
            
        # Do NOT update session history to prevent polluting context with off-topic text
        return {
            "reply": rejection,
            "session_id": session_id,
            "model_used": "rule-based",
            "context_count": 0
        }

    # 5. Manage Session History
    history = get_session(session_id) if session_id else passed_history

    try:
        # Retrieve relevant chunks from vector store
        chunks = await retriever.get_relevant_chunks(user_message)
        
        # 5. Build Prompts
        sys_prompt = prompt_builder.build_system_prompt()
        user_prompt = prompt_builder.build_user_prompt(user_message, chunks, lang)
        
        # 6. Call Ollama with history
        reply, model_used = await ollama_service.get_chat_response(sys_prompt, user_prompt, history)
        reply = reply.strip()
        
        # 7. Update session history
        if session_id:
            update_session(session_id, user_message, reply)
        
        return {
            "reply": reply
        }
    except Exception as e:
        logger.exception(f"Chat generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to generate response from AI.")


@router.post("/clear-session")
async def clear_session(session_id: str = "default"):
    """Clears the conversation history for a given session."""
    with SESSION_LOCK:
        if session_id in SESSION_MEMORY:
            SESSION_MEMORY[session_id]["history"] = []
    return {"status": "cleared", "session_id": session_id}


@router.get("/health")
async def health():
    """Returns the status of the API and its dependencies."""
    try:
        ollama_status = await ollama_service.check_ollama_status()
    except Exception as e:
        logger.warning(f"Ollama status check failed: {e}")
        ollama_status = {"status": "error", "message": str(e)}
    
    return {
        "status": "ok",
        "ollama": ollama_status["status"],
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "lms_api": config.LMS_BASE_URL,
        "chunks_indexed": embedding_service.get_count(),
        "vector_store": "ready" if embedding_service.get_count() > 0 else "empty",
        "ollama_details": ollama_status.get("message", "All systems operational")
    }
