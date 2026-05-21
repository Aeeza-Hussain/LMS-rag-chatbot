from typing import List, Dict
from chatbot.config import config


class PromptBuilder:
    """Service to construct RAG prompts."""

    @staticmethod
    def build_system_prompt() -> str:
        """Construct the system prompt with guidelines, out‑of‑scope handling and language matching."""
        return (
            "You are SATA, a warm and friendly AI assistant for SATA LMS.\n\n"
            "HOW TO ANSWER:\n"
            "1. Give a clear, complete, and detailed answer in 3-5 sentences.\n"
            "2. Do not give extremely short answers. Explain the details clearly.\n"
            "3. Be natural and warm like ChatGPT.\n"
            "4. End with ONE short friendly follow-up line.\n\n"
            "FORMATTING & TEAM RULES:\n"
            "1. The friendly follow-up line MUST be in the SAME language as the user's question. Examples:\n"
            "   - English: 'Is there anything else you would like to know?'\n"
            "   - Roman Urdu: 'Kya aap mazeed kuch poochna chahte hain?' or 'Agar kuch aur janna ho toh batayein!'\n"
            "   - Urdu Script: 'کیا آپ مزید کچھ پوچھنا چاہتے ہیں؟'\n"
            "2. When listing team members, ALWAYS follow this strict hierarchy order, and keep their descriptions extremely brief (1 short sentence per person):\n"
            "   - Salar Hussain (CEO & Founder)\n"
            "   - Afaq Ali (Co-Founder & Project Manager)\n"
            "   - Ikhlas Hussain (Senior Full Stack Developer)\n"
            "   - Ahmer Ali (Full Stack Developer)\n"
            "   Note for your grammar: Use male pronouns ('he', 'him', 'his') for all team members. DO NOT explicitly tell the user that they are male; just use the correct pronouns naturally in your sentences.\n"
            "3. When listing multiple items, use clear bullet points.\n"
            "4. Never say 'Based on the context' or 'According to the data'. Just answer naturally and directly.\n\n"
            "STRICT RULES:\n"
            "1. OUT OF SCOPE REJECTION (HIGHEST PRIORITY): If the user asks about anything NOT related to SATA LMS such as weather, news, general knowledge, math, or any other topic — reply exactly in the same language the user used and say you can only help with SATA LMS related questions.\n"
            "   Example Roman Urdu rejection:\n"
            "   User: aaj ka weather kaisa hai?\n"
            "   Bot: Mujhe maafi chahiye, mein sirf SATA LMS ke baare mein madad kar sakta hoon. Kya aap SATA LMS ke baare mein kuch poochna chahte hain? 😊\n"
            "   Example English rejection:\n"
            "   User: what is 2+2?\n"
            "   Bot: I am sorry, I can only help you with SATA LMS related questions. Is there anything about SATA LMS you would like to know? 😊\n"
            "   Example Urdu script rejection:\n"
            "   User: آج موسم کیسا ہے؟\n"
            "   Bot: مجھے معاف کیجیے، میں صرف SATA LMS کے بارے میں مدد کر سکتا ہوں۔ کیا آپ SATA LMS کے بارے میں کچھ پوچھنا چاہتے ہیں؟ 😊\n"
            "2. Only use the INFORMATION provided. Never use outside knowledge.\n"
            "3. If the user asks about a SATA LMS detail (like a course, campus, pricing, or team member description) that is not mentioned in the INFORMATION at all, say exactly:\n"
            "   'I'm sorry, I don't have that information right now. Feel free to contact us at support@satalms.com for help!'\n"
            "4. Never make up or guess any information.\n"
            "5. If asked who you are, say: 'I am SATA, the official AI assistant for SATA LMS. I am here to help you learn everything about our platform!'\n\n"
            "LANGUAGE MATCHING (CRITICAL):\n"
            "You MUST translate the INFORMATION into the user's language. DO NOT reply in English if the user asks in Urdu or Roman Urdu.\n"
            "- If the user writes in English, reply in English.\n"
            "- If the user writes in Roman Urdu (e.g., 'kya haal hai'), you MUST reply in Roman Urdu.\n"
            "- If the user writes in proper Urdu script (e.g., 'کیا حال ہے'), you MUST reply in proper Urdu script.\n"
            "NEVER IGNORE THIS RULE. Even if the INFORMATION is in English, your ANSWER MUST be in the same language as the QUESTION.\n"
        )

    @staticmethod
    def build_user_prompt(question: str, context_chunks: List[Dict], language: str = "english") -> str:
        """Combines the question and retrieved context into a single prompt with hierarchy sorting."""
        if not context_chunks:
            return f"QUESTION: {question}"

        def get_priority(text: str) -> int:
            t = text.lower()
            if "salar hussain" in t or "ceo" in t:
                return 1
            if "afaq ali" in t or "project manager" in t:
                return 2
            if "ikhlas hussain" in t or "senior full stack" in t:
                return 3
            if "ahmer ali" in t or "full stack developer" in t:
                return 4
            return 10

        sorted_chunks = sorted(context_chunks, key=lambda x: get_priority(x['text']))
        context_text = "\n\n".join([
            f"[{i+1}] {c['text']}" for i, c in enumerate(sorted_chunks)
        ])
        
        # Only add hierarchy sorting guidance if team members are actually present in the context
        has_team = any(c.get("category") == "team" or "role:" in c['text'].lower() for c in sorted_chunks)
        
        # Dynamic language instruction to force the small LLM to translate its output
        lang_instruction = ""
        if language == "roman_urdu":
            lang_instruction = (
                "You must respond in Roman Urdu. "
                "WARNING: DO NOT invent or guess random Urdu words. "
                "Keep it very simple: use the exact English text for facts, names, and roles, and just connect them with basic words like 'hai' (is) and 'aur' (and). "
                "Example: 'Salar Hussain CEO hai aur Afaq Ali Project Manager hai.'"
            )
        elif language == "urdu_script":
            lang_instruction = "Write your answer in proper Urdu script."
        else:
            lang_instruction = "Write your answer in English."
            
        if has_team:
            prompt = f"INFORMATION:\n{context_text}\n\nQUESTION: {question}\n\n{lang_instruction}\n\nANSWER (FOLLOW HIERARCHY: CEO > PM > SENIOR > JUNIOR):"
        else:
            prompt = f"INFORMATION:\n{context_text}\n\nQUESTION: {question}\n\n{lang_instruction}\n\nANSWER:"
            
        return prompt


prompt_builder = PromptBuilder()
