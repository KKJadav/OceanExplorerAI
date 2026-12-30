import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")

else:
    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-4-hydrogen",
            contents="Reply with: Gemini connection successful!"
        )

        print("SUCCESS!")
        print(response.text)

    except Exception as error:
        print("Connection failed:")
        print(type(error).__name__, error)