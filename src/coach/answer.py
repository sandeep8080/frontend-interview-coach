import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from coach.constant import CHUNKS_FILE, GENERATION_MODEL, HYBRID_SEARCH
from coach.search import SearchEngine
from coach.ui import banner, status

_client = None


def get_client() -> genai.Client:
    """Create the API client on first use, for the Generation model"""
    global _client
    if _client is None:
        load_dotenv()  # loads variables from .env into os.environ
        if not os.getenv("GEMINI_API_KEY"):
            raise ValueError("GEMINI_API_KEY not found. Did you set up your .env file?")
        _client = genai.Client()  # picks up GEMINI_API_KEY from the environment
    return _client


def format_chunks(chunks: list) -> str:
    formatted_chunks = []
    for position, chunk in enumerate(chunks, start=1):
        # print(position, chunk["file_path"], "→", chunk["sub_heading"])
        heading = chunk["heading"]
        sub_heading = chunk["sub_heading"]
        text = chunk["text"]

        header = f"{heading} -> {sub_heading}"
        content = f"Source {position}: {header} text:{text}"
        formatted_chunks.append(content)

    return "\n\n---\n\n".join(formatted_chunks)


def generate_answer(context: str, query: str) -> types.GenerateContentResponse:
    """Google Generation Model API call to get the output from the generated context for a given query"""
    print("📡 Calling the Google Generation API to get the answer")
    prompt = f"""
        Context:{context}

        Question: {query}
    """

    # With system instruction: I can control the role, tone, output text language etc. Based on that I can tune my answer.
    response: types.GenerateContentResponse = get_client().models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction="You are a React instructor or coach who is tasked to guide on the questions asked. Keep the answer in brief & simple. Answer only from the provided context & cite them by source numbers like [1]",
            # max_output_tokens=1024,
        ),
    )
    return response


def get_llm_answers(results: list, query: str) -> str | None:
    context = format_chunks(results)
    res = generate_answer(context, query)
    usage = res.usage_metadata
    if usage is not None:
        print(
            f"📊 Token information:\nInput Token Count: {usage.prompt_token_count} \tTotal Token count: {usage.total_token_count}"
        )
    return res.text


def main():
    banner("Running the Answer Script to generated prompt for the LLM model")

    search_mode = HYBRID_SEARCH
    banner(f"Running the ({search_mode.capitalize()}) search")
    mock_query = "Why does the useEffect run twice in development mode in React?"

    with status("Loading the search engine"):
        engine = SearchEngine(CHUNKS_FILE, search_mode)

    with status(f"Searching: {mock_query}") as step:
        results = engine.search(mock_query)
        step.detail = f"{len(results)} results"

    response = get_llm_answers(results, mock_query)
    print(response)


if __name__ == "__main__":
    main()
