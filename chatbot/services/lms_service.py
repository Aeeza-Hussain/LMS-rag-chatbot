from typing import List, Any, Dict, Optional
import logging
from chatbot.config import config
from chatbot.services.http_client import http_client

logger = logging.getLogger(__name__)

class LMSService:
    """Service to fetch and process data from the SATA LMS REST API."""

    def __init__(self):
        self.base_url = config.LMS_BASE_URL

    def _split_text(self, text: str, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> List[str]:
        """Simple split logic to handle large text fields."""
        if not text or len(text) <= chunk_size:
            return [text] if text else []
            
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            current_chunk.append(word)
            current_length += len(word) + 1
            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                # Keep some overlap
                overlap_count = max(1, int(len(current_chunk) * (overlap / chunk_size)))
                current_chunk = current_chunk[-overlap_count:]
                current_length = sum(len(w) + 1 for w in current_chunk)
                
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def _safe(self, value: Any) -> str:
        """Helper to ensure a value is a string and not None."""
        return str(value) if value is not None else "N/A"

    def _add_chunk(self, chunks: List[Dict], text: str, category: str):
        """Helper to append a formatted chunk to the list if text is present."""
        if text.strip():
            chunks.append({
                "text": text.strip(),
                "category": category
            })

    async def fetch_lms_chunks(self) -> List[Dict[str, Any]]:
        """Fetches data from the SATA LMS API and converts it into text chunks."""
        chunks = []
        
        import asyncio
        client = http_client.get_client()
        target_url = self.base_url
        response = None
        
        for attempt in range(3):
            try:
                response = await client.get(target_url, timeout=config.LMS_TIMEOUT)
                response.raise_for_status()
                break
            except Exception as e:
                logger.warning(f"LMS API connection failed (Attempt {attempt+1}/3): {e}")
                if attempt == 2:
                    logger.error("All connection attempts to LMS API failed.")
                    return []
                await asyncio.sleep(2 ** attempt)  # Exponential backoff: 1s, 2s

        try:
            data = response.json()
            
            # Flexible parsing: use 'data' key if it exists, otherwise use the root object
            content = data.get("data") if isinstance(data, dict) and isinstance(data.get("data"), dict) else data
            
            if not isinstance(content, dict):
                logger.error("API response is not a valid JSON object/dictionary.")
                return []

            
            # 1. LMS Info
            lms_info = content.get("lms_info", {})
            if lms_info:
                text = f"SATA LMS Name: {self._safe(lms_info.get('lms_name'))}\nTagline: {self._safe(lms_info.get('tagline'))}\nAbout: {self._safe(lms_info.get('about_us'))}"
                self._add_chunk(chunks, text, "lms_info")
            
            # 2. Courses
            for course in content.get("courses", []):
                text = f"Course: {self._safe(course.get('name'))} ({self._safe(course.get('code'))})\nDescription: {self._safe(course.get('description'))}\nDuration: {self._safe(course.get('duration'))}\nCredit Hours: {self._safe(course.get('credit_hours'))}"
                self._add_chunk(chunks, text, "course")
            
            # 3. Campuses
            for campus in content.get("campuses", []):
                text = f"Campus: {self._safe(campus.get('name'))}\nAddress: {self._safe(campus.get('address'))}\nPhone: {self._safe(campus.get('phone'))}\nEmail: {self._safe(campus.get('email'))}"
                self._add_chunk(chunks, text, "campus")

            # 4. Admission Sessions
            for s in content.get("admission_sessions", []):
                text = f"Admission Session: {self._safe(s.get('name'))} ({self._safe(s.get('year'))})\nDates: {self._safe(s.get('start_date'))} to {self._safe(s.get('end_date'))}"
                self._add_chunk(chunks, text, "admission")

            # 5. Team Members
            for member in content.get("team", []):
                text = f"SATA LMS Team Member: {self._safe(member.get('name'))}\nRole: {self._safe(member.get('role'))}"
                self._add_chunk(chunks, text, "team")

            # 6. About Us / Story
            about = content.get("about", {})
            if about:
                self._add_chunk(chunks, f"About SATA LMS: {self._safe(about.get('hero_title'))}\n{self._safe(about.get('hero_subtitle'))}", "about")
                story_title = about.get('story_title', 'Our Story')
                story_content = about.get('story_content', '')
                if story_content:
                    for i, sc in enumerate(self._split_text(story_content)):
                        self._add_chunk(chunks, f"{story_title} (Part {i+1}): {sc}", "about")
                
                for val in about.get("values", []):
                    self._add_chunk(chunks, f"Core Value: {self._safe(val.get('title'))} - {self._safe(val.get('description'))}", "about")

            # 7. Features
            features_data = content.get("features", [])
            if isinstance(features_data, dict):
                # Handle old dict format if needed
                if features_data.get("hero_title"):
                    self._add_chunk(chunks, f"LMS Features Overview: {features_data.get('hero_title')}\n{features_data.get('hero_subtitle', '')}", "feature")
                features_list = features_data.get("core_features", [])
            else:
                features_list = features_data

            for feat in features_list:
                if isinstance(feat, dict):
                    self._add_chunk(chunks, f"SATA LMS Feature: {self._safe(feat.get('title'))}\nDescription: {self._safe(feat.get('description'))}", "feature")

            # 8. Services
            for svc in content.get("services", []):
                self._add_chunk(chunks, f"SATA LMS Service: {self._safe(svc.get('title'))}\nDescription: {self._safe(svc.get('description'))}", "service")

            # 9. Pricing Plans & Packages
            pricing_data = content.get("pricing", [])
            for plan in pricing_data:
                if isinstance(plan, dict):
                    name = plan.get('name', 'Plan')
                    m_price = plan.get('monthly_price', 'N/A')
                    a_price = plan.get('annual_price', 'N/A')
                    self._add_chunk(chunks, f"SATA LMS Pricing Plan: {name}\nMonthly Price: ${m_price}\nAnnual Price: ${a_price}", "pricing")
            
            for pkg in content.get("packages", []):
                text = f"SATA LMS Package: {self._safe(pkg.get('name'))}\nPrice: {self._safe(pkg.get('price'))}\nDuration: {self._safe(pkg.get('duration'))}"
                self._add_chunk(chunks, text, "pricing")

            # 10. Contact Info
            contact = content.get("contact", {})
            if contact:
                text = f"Contact Support: Email: {self._safe(contact.get('email'))}, Phone: {self._safe(contact.get('phone'))}, Address: {self._safe(contact.get('address'))}"
                self._add_chunk(chunks, text, "contact")
            elif lms_info.get("contact_email"):
                text = f"Contact Support: Email: {self._safe(lms_info.get('contact_email'))}, Phone: {self._safe(lms_info.get('contact_phone'))}, Address: {self._safe(lms_info.get('address'))}"
                self._add_chunk(chunks, text, "contact")

            # 11. Pages / Web Content
            for page in content.get("pages", []):
                title = page.get('title', page.get('slug', 'Untitled Page'))
                pg_content = page.get('content', '')
                if pg_content:
                    for i, pc in enumerate(self._split_text(pg_content)):
                        self._add_chunk(chunks, f"Page: {title} (Segment {i+1})\nContent: {pc}", "page")

            if not chunks:
                logger.warning("API connected but no usable content chunks were generated.")

        except Exception as e:
            logger.error(f"Failed to fetch LMS data: {str(e)}")
                
        return chunks

lms_service = LMSService()
