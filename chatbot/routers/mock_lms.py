from fastapi import APIRouter, HTTPException
from typing import Dict

router = APIRouter()

# Sample data that mimics the real LMS API response structure
MOCK_DATA = {
    "status": True,
    "message": "SUCCESS",
    "data": {
        "lms_info": {
            "tagline": "Quality Learning Management System",
            "about_us": "Providing top-tier management solutions for modern schools."
        },
        "team": [
            {
                "name": "Salar Hussain",
                "role": "CEO & Founder",
                "image": "assets/images/salar.jpg"
            },
            {
                "name": "Afaq Ali",
                "role": "Co-Founder & Project Manager",
                "image": "assets/images/afaq.jpg"
            },
            {
                "name": "Ikhlas Hussain",
                "role": "Senior Full Stack Developer & Team Lead",
                "image": "assets/images/ikhlas.jpg"
            },
            {
                "name": "Ahmer Ali",
                "role": "Full Stack Developer",
                "image": "assets/images/ahmer.jpg"
            }
        ],
        "about": {
            "hero_title": "Redefining Education Management",
            "hero_subtitle": "Our mission is to empower educational institutions with the most advanced, user-friendly, and scalable management platform.",
            "story_title": "Our Story",
            "story_content": "SATA LMS was born out of a simple need: to bridge the gap between traditional teaching and modern administration. We started as a small tool for one school and grew into a nationwide platform.",
            "values": [
                {
                    "title": "Innovation",
                    "description": "We are constantly looking for new ways to improve our platform and provide more value to our users."
                },
                {
                    "title": "Empowerment",
                    "description": "We believe that education is the key to unlocking potential, and we are committed to helping schools succeed."
                }
            ]
        },
        "features": [
            {
                "title": "Smart Attendance",
                "description": "Automated attendance tracking using QR codes and biometrics."
            },
            {
                "title": "Fee Management",
                "description": "Seamless fee collection with automated invoicing and online payments."
            }
        ],
        "services": [
            {
                "title": "Custom Implementation",
                "description": "Tailored setup and training for your specific institution needs."
            }
        ],
        "pricing": [
            {
                "name": "Basic",
                "monthly_price": "99.99",
                "annual_price": "999.99"
            },
            {
                "name": "Enterprise",
                "monthly_price": "499.99",
                "annual_price": "4999.99"
            }
        ]
    }
}

# Endpoint that mimics /api/v1/public/chatbot-data
@router.get("/data")
async def get_chatbot_data():
    return MOCK_DATA

# Endpoint that mimics /api/v1/public/page-content?slug=...
@router.get("/api/v1/public/page-content")
async def get_page_content(slug: str):
    # Find the page in the mock data
    pages = MOCK_DATA["data"].get("pages", [])
    for pg in pages:
        if pg.get("slug") == slug:
            return {"status": True, "data": pg}
    raise HTTPException(status_code=404, detail="Page not found")
