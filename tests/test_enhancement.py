import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

root_dir = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=root_dir / ".env")

def test_gemini_spell_correction():
    api_key = os.environ.get("GEMINI_API_KEY").strip('"').strip("'")
    client = genai.Client(api_key=api_key)
    
    prompt = "Correct this movie query. Output ONLY the corrected text: briish bear"
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    
    result = response.text.strip().lower()
    assert "british bear" in result
