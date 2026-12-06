
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

from llm_client import call_llm, reset_client_stats
import llm_client


# ============================================================
# DEMONSTRATION A: 401 AND 404
# ============================================================

print("\n========== DEMO A: STATUS CODES ==========")

mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Missing Authorization status:", response.status_code)

mock_llm.reset()

response = mock_llm.post(
    "https://wrong-url.com",
    headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "application/json"
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Wrong URL status:", response.status_code)


# ============================================================
# DEMONSTRATION B: FINISH REASON LENGTH
# ============================================================

print("\n========== DEMO B: TOKEN LIMIT ==========")

mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "application/json"
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "What is my name?"}
        ],
        "temperature": 0.0,
        "max_tokens": 3
    }
)

print("Response:", response.json()["choices"][0]["message"]["content"])
print("Finish reason:", response.json()["choices"][0]["finish_reason"])


# ============================================================
# DEMONSTRATION C: MODEL MEMORY
# ============================================================

print("\n========== DEMO C: MODEL MEMORY ==========")

mock_llm.reset()

answer1 = call_llm([
    {"role": "user", "content": "What is my name?"}
])

print("Without previous conversation:", answer1)

mock_llm.reset()

answer2 = call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
])

print("With previous conversation:", answer2)


# ============================================================
# DEMONSTRATION D: RATE LIMITING AND RETRIES
# ============================================================

print("\n========== DEMO D: RATE LIMITING ==========")

mock_llm.reset()
reset_client_stats()

for i in range(30):
    call_llm([
        {"role": "user", "content": f"Simple request number {i + 1}"}
    ])

print("Successful requests:", 30)
print("Recovered rate limits:", llm_client.RECOVERED_RATE_LIMITS)
print("Total mock post calls:", mock_llm._state["calls"])
