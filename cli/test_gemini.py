import os
from dotenv import load_dotenv
from google import genai

# 1. Load the environment variables from the .env file
load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

# Safety check for the key
if not api_key:
    print("Error: GEMINI_API_KEY not found. Check your .env file!")
    exit(1)

print(f"Using key {api_key[:6]}...")

# 2. Initialize the Gemini client
# Note: Ensure you have 'google-genai' installed via: uv add google-genai
client = genai.Client(api_key=api_key)

# 3. Call the Gemini API
# We use gemini-2.5-flash as per the assignment instructions
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum."
)

# 4. Print the text response
print("\n--- Response ---")
print(response.text)
print("----------------\n")

# 5. Print token usage in the specific format required
print(f"Prompt Tokens: {response.usage_metadata.prompt_token_count}")
print(f"Response Tokens: {response.usage_metadata.candidates_token_count}")
