
import os
import time
import warnings
from pathlib import Path
import sys

# Add project root so src/llm_client.py can import mock_llm.py.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm


MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05

RECOVERED_RATE_LIMITS = 0


def reset_client_stats():
    """Reset the count of rate-limited requests successfully recovered."""
    global RECOVERED_RATE_LIMITS
    RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the offline mock or configured live endpoint.

    Retry HTTP 429 responses up to three times with exponential backoff.
    Return the generated assistant text when the request succeeds.
    """
    global RECOVERED_RATE_LIMITS

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        import requests

        url = os.getenv(
            "LLM_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY environment variable is required in live mode."
            )

        post_request = requests.post
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    else:
        url = mock_llm.URL
        post_request = mock_llm.post
        headers = {
            "Authorization": "Bearer offline-test-token",
            "Content-Type": "application/json"
        }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for retry_number in range(4):
        response = post_request(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if retry_number > 0:
                RECOVERED_RATE_LIMITS += 1

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens was reached.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError(
                    "LLM request failed: rate limit exceeded after 3 retries."
                )

            delay = BASE_DELAY * (2 ** retry_number)
            time.sleep(delay)
            continue

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"LLM request failed with HTTP {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
