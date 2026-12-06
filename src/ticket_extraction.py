
import sys
import json
from pathlib import Path

import pandas as pd

from pydantic import BaseModel, Field, ValidationError
from typing import Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.messages import AIMessage, HumanMessage


# --------------------------------------------------
# PROJECT PATHS AND LLM CLIENT
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import mock_llm
import llm_client

from llm_client import call_llm


# --------------------------------------------------
# 1. PYDANTIC MODEL
# --------------------------------------------------

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# --------------------------------------------------
# 2. PYDANTIC VALIDATION DEMONSTRATIONS
# --------------------------------------------------

def demonstrate_validation():
    """Demonstrate type coercion and validation errors."""

    print("\n========== PYDANTIC VALIDATION DEMOS ==========")

    # String "3" is automatically converted to integer 3.
    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("\nString to integer coercion:")
    print("Input urgency: '3'")
    print("Output urgency:", record.urgency)
    print("Output type:", type(record.urgency))

    # Invalid urgency: must be between 1 and 5.
    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid urgency:")

        for item in error.errors():
            print(
                "Field:", item["loc"],
                "| Error type:", item["type"]
            )

    # Invalid category: not in the Literal choices.
    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid category:")

        for item in error.errors():
            print(
                "Field:", item["loc"],
                "| Error type:", item["type"]
            )


# --------------------------------------------------
# 3. CONVERT LANGCHAIN MESSAGES TO LLM MESSAGES
# --------------------------------------------------

def call_prompt(prompt_value):
    """Convert LangChain prompt messages and call the LLM."""

    messages = []

    for message in prompt_value.to_messages():

        if message.type == "system":
            role = "system"

        elif message.type == "human":
            role = "user"

        elif message.type == "ai":
            role = "assistant"

        else:
            continue

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)


def convert_messages(messages):
    """Convert LangChain message objects into API message dictionaries."""

    converted = []

    for message in messages:

        if message.type == "system":
            role = "system"

        elif message.type == "human":
            role = "user"

        elif message.type == "ai":
            role = "assistant"

        else:
            continue

        converted.append({
            "role": role,
            "content": message.content
        })

    return converted


# --------------------------------------------------
# 4. STRUCTURED OUTPUT PROMPT
# --------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

system_prompt = """
TICKET EXTRACTOR

Extract the required information from the support ticket.

Follow the output format instructions exactly.

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)

# LangChain pipeline:
# Prompt -> LLM function -> String output parser

chain = prompt | call_prompt | StrOutputParser()


# --------------------------------------------------
# 5. EXTRACT ONE TICKET WITH RETRIES
# --------------------------------------------------

def extract_ticket(ticket_text):
    """Extract and validate one ticket with up to two retries."""

    prompt_value = prompt.invoke({
        "ticket": ticket_text
    })

    messages = prompt_value.to_messages()

    # First attempt
    response = chain.invoke({
        "ticket": ticket_text
    })

    attempts = 1

    while True:

        try:
            record = parser.parse(response)

            return {
                "status": "valid",
                "attempts": attempts,
                "record": record
            }

        except (ValidationError, Exception) as error:

            # Maximum total attempts = 3
            if attempts >= 3:

                return {
                    "status": "manual_review",
                    "attempts": attempts,
                    "record": None
                }

            # Add the invalid LLM response as an assistant message.
            messages.append(
                AIMessage(content=response)
            )

            # Ask the LLM to correct its response.
            messages.append(
                HumanMessage(
                    content=f"VALIDATION ERROR: {error}"
                )
            )

            attempts += 1

            retry_messages = convert_messages(messages)

            response = call_llm(retry_messages)


# --------------------------------------------------
# 6. PROCESS ALL TICKETS
# --------------------------------------------------

def main():
    """Process all support tickets and save structured JSONL output."""

    demonstrate_validation()

    tickets_path = ROOT / "data" / "raw" / "tickets.csv"

    output_path = (
        ROOT / "outputs" / "ticket_extraction.jsonl"
    )

    tickets = pd.read_csv(tickets_path)

    # Reset the mock LLM before processing.
    mock_llm.reset()
    llm_client.reset_client_stats()

    results = []

    for _, row in tickets.iterrows():

        ticket_id = row["ticket_id"]
        ticket_text = row["text"]

        result = extract_ticket(ticket_text)

        output_record = {
            "ticket_id": ticket_id,
            "status": result["status"],
            "attempts": result["attempts"],
            "record": (
                result["record"].model_dump()
                if result["record"] is not None
                else None
            )
        }

        results.append(output_record)

    # Save one JSON object per line.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        for item in results:
            file.write(
                json.dumps(item) + "\n"
            )

    # --------------------------------------------------
    # 7. RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    valid = results_df[
        results_df["status"] == "valid"
    ]

    manual_review = results_df[
        results_df["status"] == "manual_review"
    ]

    first_try = valid[
        valid["attempts"] == 1
    ]

    after_retry = valid[
        valid["attempts"] > 1
    ]

    valid_records = [
        item["record"]
        for item in results
        if item["record"] is not None
    ]

    refund_count = sum(
        record["wants_refund"]
        for record in valid_records
    )

    missing_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    print("\n========== EXTRACTION RESULTS ==========")

    print("Total tickets:", len(results))
    print("Valid records:", len(valid))
    print("Valid on first attempt:", len(first_try))
    print("Valid after retry:", len(after_retry))
    print("Manual review:", len(manual_review))

    print("\n========== FIELD STATISTICS ==========")

    print("Wants refund = True:", refund_count)
    print(
        "Missing subscriber IDs:",
        missing_subscriber_count
    )

    print("\n========== RETRY STATISTICS ==========")

    print(
        "Recovered rate limits:",
        llm_client.RECOVERED_RATE_LIMITS
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
