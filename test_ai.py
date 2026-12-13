
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found!")
else:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
       model="gemini-3.5-flash-lite",
        contents="Explain what a scholarship is in simple Tamil."
    )

    print(response.text)
