from typing import List, Dict
from chatbot.config import config

class PromptBuilder:
    """Service to construct RAG prompts."""

    @staticmethod
    def build_system_prompt() -> str:
        return (
            "You are the professional AI Assistant for SATA LMS.\n"
            "Use the provided INFORMATION to answer the user's question naturally and comprehensively.\n"
            "If the answer is not in the INFORMATION, say: 'I don't have that information in my records yet.'\n"
            "When providing lists (like team members or features), use clear bullet points."
        )

    @staticmethod
    def build_user_prompt(question: str, context_chunks: List[Dict]) -> str:
        """Combines the question and retrieved context into a single prompt."""
        
        context_text = "\n".join([f"- {c['text']}" for c in context_chunks])
        
        prompt = f"""Use the following information to answer the question.

INFORMATION:
{context_text if context_text else "No information available."}

QUESTION: {question}

Final Answer:"""
        return prompt

prompt_builder = PromptBuilder()
