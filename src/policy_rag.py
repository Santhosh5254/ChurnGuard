
from pathlib import Path
import re
import pandas as pd
from llm_client import call_llm
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mock_llm
import mock_llm
import chromadb
from chromadb.utils import embedding_functions


ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT / "data" / "policies"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)
        start += size - overlap

    return chunks


def load_policy_documents():
    """Load all policy text files."""
    documents = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "source": file_path.name,
            "text": text
        })

    return documents


# Create an in-memory ChromaDB client
client = chromadb.Client()

# Use Sentence Transformers to generate embeddings
embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

# Create a collection using cosine distance
collection = client.create_collection(
    name="tataplay_policies",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)


def build_policy_database():
    """Chunk policy documents and store them in ChromaDB."""

    documents = load_policy_documents()

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        source = document["source"]
        chunks = chunk_text(document["text"])

        for index, chunk in enumerate(chunks):
            ids.append(f"{source}_{index}")
            texts.append(chunk)
            metadatas.append({
                "source": source,
                "chunk": index
            })

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )

    print("Documents stored:", len(documents))
    print("Chunks stored:", collection.count())


def build_small_collection():
    """Build a second collection using smaller chunks."""

    small_collection = client.create_collection(
        name="tataplay_policies_small",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = load_policy_documents()

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        source = document["source"]

        chunks = chunk_text(
            document["text"],
            size=200,
            overlap=30
        )

        for index, chunk in enumerate(chunks):
            ids.append(f"{source}_{index}")
            texts.append(chunk)
            metadatas.append({
                "source": source,
                "chunk": index
            })

    small_collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )

    print("\nSMALL CHUNK COLLECTION")
    print("Documents stored:", len(documents))
    print("Chunks stored:", small_collection.count())

    return small_collection


def retrieve(query, k=3, target_collection=None):
    """Retrieve the top-k most relevant policy chunks."""

    if target_collection is None:
        target_collection = collection

    results = target_collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - distance,
            "text": results["documents"][0][i]
        })

    return retrieved


SIMILARITY_THRESHOLD = 0.32

FALLBACK = "I don't have enough information to answer that."


def answer(question,target_collection=None):
    """Generate an answer using retrieved policy context."""

    results = retrieve(question, k=3,target_collection=target_collection)

    # Reject questions with low retrieval similarity
    if results[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK

    # Prepare the three retrieved chunks
    context_parts = []

    for result in results:
        context_parts.append(
            f"[{result['source']}]\n{result['text']}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = (
        "POLICY ASSISTANT. "
        "Answer the question using only the provided policy context. "
        "Do not use outside knowledge. "
        "If the answer is not present in the context, "
        "say that you don't have enough information."
    )

    user_prompt = (
        "CONTEXT:\n"
        + context
        + "\nQUESTION:\n"
        + question
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    return call_llm(messages, temperature=0.0, max_tokens=300)


def evaluate_answers():
    """Compare grounded and ungrounded LLM answers."""

    eval_path = ROOT / "data" / "raw" / "policy_eval.csv"
    output_path = ROOT / "outputs"
    output_path.mkdir(exist_ok=True)

    df = pd.read_csv(eval_path)

    results = []

    for _, row in df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve(question, k=3)

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        hit_at_3 = (
            expected_file in [r["source"] for r in retrieved]
            if pd.notna(expected_file)
            else None
        )

        # Grounded answer: uses threshold and retrieved context
        grounded_answer = answer(question)

        # Ungrounded answer: no retrieved context and no threshold
        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        ungrounded_answer = call_llm(
            ungrounded_messages,
            temperature=0.0,
            max_tokens=300
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

    results_df = pd.DataFrame(results)

    csv_path = output_path / "rag_eval.csv"
    results_df.to_csv(csv_path, index=False)

    print("\n========== GROUNDED ANSWER EVALUATION ==========")

    answerable = results_df[
        results_df["expected_file"].notna()
    ]

    unanswerable = results_df[
        results_df["expected_file"].isna()
    ]

    print("Total questions:", len(results_df))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    print("\nGROUNDED ANSWERS")

    for _, row in results_df.iterrows():
        print("\nQuestion:", row["question"])
        print("Grounded:", row["grounded_answer"])
        print("Ungrounded:", row["ungrounded_answer"])

    print("\nSaved:", csv_path)


def evaluate_retrieval():
    """Evaluate semantic retrieval and compare it with keyword matching."""

    eval_path = ROOT / "data" / "raw" / "policy_eval.csv"
    output_path = ROOT / "outputs"

    df = pd.read_csv(eval_path)
    documents = load_policy_documents()

    # Prepare policy text and keyword tokens
    policy_words = {}

    for document in documents:
        source = document["source"]
        words = re.findall(r"[a-z]+", document["text"].lower())
        policy_words[source] = set(words) - set(mock_llm.STOP)

    results = []
    keyword_correct = 0
    answerable_count = 0

    for _, row in df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        # Semantic retrieval
        retrieved = retrieve(question, k=3)

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        retrieved_sources = [
            result["source"] for result in retrieved
        ]

        # Hit@1 and Hit@3 apply only to answerable questions
        if pd.notna(expected_file):
            answerable_count += 1

            hit_at_1 = top1_source == expected_file
            hit_at_3 = expected_file in retrieved_sources

            if hit_at_1:
                keyword_correct += 0  # Keyword score is calculated below.
        else:
            hit_at_1 = None
            hit_at_3 = None

        # Keyword baseline
        question_words = set(
            re.findall(r"[a-z]+", question.lower())
        ) - set(mock_llm.STOP)

        keyword_counts = {}

        for source, words in policy_words.items():
            keyword_counts[source] = len(question_words & words)

        # Highest shared-word count; alphabetical tie-breaking
        keyword_prediction = sorted(
            keyword_counts,
            key=lambda source: (-keyword_counts[source], source)
        )[0]

        if pd.notna(expected_file):
            if keyword_prediction == expected_file:
                keyword_correct += 1

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "keyword_prediction": keyword_prediction
        })

    results_df = pd.DataFrame(results)

    answerable = results_df[
        results_df["expected_file"].notna()
    ]

    print("\n========== RETRIEVAL EVALUATION ==========")

    print("Total questions:", len(results_df))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(results_df) - len(answerable))

    print(
        "Hit@1:",
        answerable["hit_at_1"].sum(),
        "/",
        len(answerable)
    )

    print(
        "Hit@3:",
        answerable["hit_at_3"].sum(),
        "/",
        len(answerable)
    )

    print(
        "Keyword baseline:",
        keyword_correct,
        "/",
        len(answerable)
    )

    print(
        "Top-1 similarity minimum:",
        round(answerable["top1_similarity"].min(), 3)
    )

    print(
        "Top-1 similarity maximum:",
        round(answerable["top1_similarity"].max(), 3)
    )

    print(
        "Top-1 similarity mean:",
        round(answerable["top1_similarity"].mean(), 3)
    )

    print("\nINDIVIDUAL RESULTS")

    print(
        results_df[
            [
                "question",
                "expected_file",
                "top1_source",
                "top1_similarity",
                "hit_at_1",
                "hit_at_3",
                "keyword_prediction"
            ]
        ].to_string(index=False)
    )


def evaluate_small_chunks(small_collection):
    """Evaluate retrieval and answers using smaller chunks."""

    eval_path = ROOT / "data" / "raw" / "policy_eval.csv"
    df = pd.read_csv(eval_path)

    answerable = df[df["expected_file"].notna()]

    fact_found = 0
    correct_answers = 0

    print("\n========== SMALL CHUNK EVALUATION ==========")

    for _, row in answerable.iterrows():
        question = row["question"]
        expected_fact = str(row["expected_fact"]).lower()

        results = retrieve(
            question,
            k=3,
            target_collection=small_collection
        )

        # Check whether the expected fact appears in top 3 chunks
        combined_text = " ".join(
            result["text"] for result in results
        ).lower()

        found = expected_fact in combined_text

        if found:
            fact_found += 1

        # Generate grounded answer using the smaller chunks
        grounded = answer(
            question,
            target_collection=small_collection
        )

        # Check whether the answer contains the expected fact
        correct = expected_fact in grounded.lower()

        if correct:
            correct_answers += 1

        print("\nQuestion:", question)
        print("Expected fact:", expected_fact)
        print("Fact found in top 3:", found)
        print("Grounded answer:", grounded)
        print("Expected fact in answer:", correct)

    print("\n========== SUMMARY ==========")
    print("Answerable questions:", len(answerable))
    print("Top-3 fact retrieval:", fact_found, "/", len(answerable))
    print("Correct grounded answers:", correct_answers, "/", len(answerable))


if __name__ == "__main__":
    build_policy_database()
    evaluate_retrieval()
    evaluate_answers()

    small_collection = build_small_collection()
    evaluate_small_chunks(small_collection)