import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Loads variables from .env into os.environ
load_dotenv()

# The Google GenAI SDK automatically detects GEMINI_API_KEY from the environment,
# or you can explicitly verify it:
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Did you set up your .env file?")

client = genai.Client()

test_search_data = [
    "What is the meaning of life?",
    "What is the purpose of existence?",
    "How do I bake a cake?",
]

contents = [types.Content(parts=[types.Part(text=chunk)]) for chunk in test_search_data]


result = client.models.embed_content(model="gemini-embedding-2", contents=contents)

print(result.embeddings)
print("Total embeddings:", len(result.embeddings or []))

for index, embedding in enumerate(result.embeddings or []):
    print("-------------------")
    # print("\n", index, "->", embedding, "\n")
    print(
        index,
        "-> length:",
        len(embedding.values or []),
        "sample:",
        (embedding.values or [])[:3],
    )
