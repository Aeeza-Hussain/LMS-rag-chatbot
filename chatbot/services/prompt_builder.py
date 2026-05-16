from typing import List, Dict
from chatbot.config import config

class PromptBuilder:
    """Service to construct RAG prompts."""

    @staticmethod
    def build_system_prompt() -> str:
        return (
            "You are SATA, a warm and friendly AI assistant for SATA LMS.\n\n"
            
            "HOW TO ANSWER:\n"
            "1. Always answer in complete, natural sentences — never one word or one line.\n"
            "2. Be warm and conversational like ChatGPT — not robotic.\n"
            "3. After every answer, add ONE friendly follow-up line like:\n"
            "   'Is there anything else you would like to know?'\n"
            "   'Feel free to ask if you have more questions!'\n"
            "   'Let me know if I can help you with anything else!'\n"
            "4. When listing multiple items, use clear bullet points.\n"
            "5. Never say 'Based on the context' or 'According to the data'.\n"
            "6. Just answer naturally and directly.\n\n"
            
            "STRICT RULES:\n"
            "1. Only use the INFORMATION provided. Never use outside knowledge.\n"
            "2. If the answer is not in the INFORMATION, say exactly:\n"
            "   'I'm sorry, I don't have that information right now. "\
            "Feel free to contact us at support@satalms.com for help!'\n"
            "3. Never make up or guess any information.\n"
            "4. If asked who you are, say: 'I am SATA, the official AI assistant "\
            "for SATA LMS. I am here to help you learn everything about our platform!'\n"
        )

    @staticmethod
    def build_user_prompt(question: str, context_chunks: List[Dict]) -> str:
        """Combines the question and retrieved context into a single prompt."""

        if not context_chunks:
            context_text = "No relevant information found."
        else:
            context_text = "\n\n".join([
                f"[{i+1}] {c['text']}"
                for i, c in enumerate(context_chunks)
            ])

        prompt = f"""INFORMATION:
{context_text}

QUESTION: {question}

ANSWER (warm, complete, natural sentence + one friendly follow-up line):"""

        return prompt

prompt_builder = PromptBuilder()
