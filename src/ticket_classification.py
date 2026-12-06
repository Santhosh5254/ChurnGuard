import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import mock_llm
import llm_client
from llm_client import call_llm


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

tickets = pd.read_csv(ROOT / "data/raw/tickets.csv")
examples = pd.read_csv(ROOT / "data/raw/few_shot_examples.csv")

# Remove the four unreadable tickets.
tickets = tickets[tickets["text"].str.strip() != "..."].copy()

print("Readable tickets:", len(tickets))


# --------------------------------------------------
# 2. FUNCTION TO CALL LLM THROUGH LANGCHAIN
# --------------------------------------------------

def call_prompt(prompt_value):
    """
    Convert LangChain messages into the role/content format
    expected by call_llm and return the model response.
    """
    messages = prompt_value.to_messages()

    formatted_messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in messages:
        formatted_messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(formatted_messages)


# --------------------------------------------------
# 3. WEAK PROMPT
# --------------------------------------------------

weak_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "{ticket}")
])

weak_chain = weak_prompt | call_prompt | StrOutputParser()


# --------------------------------------------------
# 4. STRONG ZERO-SHOT PROMPT
# --------------------------------------------------

strong_system = """
TICKET CLASSIFIER

You are a customer support ticket classification system.

Your task is to classify the given customer support ticket
into exactly one of these four categories:

- billing
- signal
- plan_change
- cancellation

Choose only one category from the allowed labels.
Do not create new labels.

Return only the label.
Do not provide explanations or additional text.
"""

zero_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system),
    ("human", "{ticket}")
])

zero_shot_chain = zero_shot_prompt | call_prompt | StrOutputParser()


# --------------------------------------------------
# 5. FEW-SHOT PROMPT
# --------------------------------------------------

example_text = "\n\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

few_shot_system = f"""
{strong_system}

Here are examples of correctly classified tickets.
Follow the same classification pattern.

{example_text}
"""

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system),
    ("human", "{ticket}")
])

few_shot_chain = few_shot_prompt | call_prompt | StrOutputParser()


# --------------------------------------------------
# 6. CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify_tickets(chain, prompt_name):
    """
    Classify all readable tickets using the supplied chain.
    Reset mock state and rate-limit statistics before each run.
    """
    mock_llm.reset()
    llm_client.reset_client_stats()

    predictions = []

    for _, row in tickets.iterrows():
        prediction = chain.invoke({
            "ticket": row["text"]
        })

        predictions.append(prediction.strip().lower())

    recovered = llm_client.RECOVERED_RATE_LIMITS

    print(f"\n========== {prompt_name} ==========")
    print("Total tickets:", len(predictions))
    print("Valid labels:", sum(
        prediction in {
            "billing",
            "signal",
            "plan_change",
            "cancellation"
        }
        for prediction in predictions
    ))
    print("Recovered rate limits:", recovered)

    return predictions


# --------------------------------------------------
# 7. RUN ALL THREE PROMPTS
# --------------------------------------------------

weak_predictions = classify_tickets(
    weak_chain,
    "WEAK PROMPT"
)

zero_shot_predictions = classify_tickets(
    zero_shot_chain,
    "ZERO-SHOT PROMPT"
)

few_shot_predictions = classify_tickets(
    few_shot_chain,
    "FEW-SHOT PROMPT"
)


# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

valid_labels = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def evaluate_predictions(name, predictions):
    """
    Calculate valid prediction count and accuracy
    against the actual ticket categories.
    """
    valid_count = sum(
        prediction in valid_labels
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets) * 100

    print(f"\n{name}")
    print("Valid predictions:", valid_count, "/", len(tickets))
    print("Correct predictions:", correct_count)
    print(f"Accuracy: {accuracy:.2f}%")

    return accuracy


weak_accuracy = evaluate_predictions(
    "WEAK PROMPT RESULTS",
    weak_predictions
)

zero_shot_accuracy = evaluate_predictions(
    "ZERO-SHOT RESULTS",
    zero_shot_predictions
)

few_shot_accuracy = evaluate_predictions(
    "FEW-SHOT RESULTS",
    few_shot_predictions
)


# --------------------------------------------------
# 9. SAVE CLASSIFICATION RESULTS
# --------------------------------------------------

results = pd.DataFrame({
    "ticket_id": tickets["ticket_id"].values,
    "true_category": tickets["true_category"].values,
    "zero_shot": zero_shot_predictions,
    "few_shot": few_shot_predictions
})

output_path = ROOT / "outputs/ticket_classification.csv"
results.to_csv(output_path, index=False)

print("\nSaved:", output_path)


# --------------------------------------------------
# 10. DISPLAY FEW-SHOT CLASSIFICATION ERRORS
# --------------------------------------------------

errors = results[
    results["few_shot"] != results["true_category"]
]

print("\n========== FEW-SHOT CLASSIFICATION ERRORS ==========")
print("Number of errors:", len(errors))

error_details = tickets[
    tickets["ticket_id"].isin(errors["ticket_id"])
].merge(
    errors,
    on=["ticket_id", "true_category"]
)

print(
    error_details[
        ["ticket_id", "text", "true_category", "few_shot"]
    ].to_string(index=False)
)