import os
import time
import joblib
import pandas as pd
import requests
import streamlit as st

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# 1. Configuration
# --------------------------------

st.set_page_config(
    page_title="Adaptive LLM Model Selection",
    page_icon="🤖",
    layout="wide"
)

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

CONFIDENCE_THRESHOLD = 0.60
SIMILARITY_THRESHOLD = 0.45

# Add verified provider pricing later.
# Prices are USD per 1 million tokens.

MODEL_PRICING = {
    "Gemini 3.5 Flash Lite": {
        "input": None,
        "output": None
    },
    "Groq Qwen 3.8 27B": {
        "input": None,
        "output": None
    },
    "NVIDIA Nemotron 3 Ultra": {
        "input": None,
        "output": None
    }
}


# --------------------------------
# 2. Load trained ML components
# --------------------------------

@st.cache_resource
def load_models():

    classifier = joblib.load("classifier.pkl")

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    reference = joblib.load("training_reference.pkl")

    return (
        classifier,
        embedding_model,
        reference["embeddings"]
    )


try:
    classifier, embedding_model, reference_embeddings = load_models()

except Exception as e:
    st.error(f"Could not load trained models: {e}")
    st.stop()


# --------------------------------
# 3. Query classification
# --------------------------------

def analyze_query(question):

    query_vector = embedding_model.encode([question])

    prediction = classifier.predict(query_vector)[0]

    probabilities = classifier.predict_proba(query_vector)[0]

    confidence = float(max(probabilities))

    similarities = cosine_similarity(
        query_vector,
        reference_embeddings
    )[0]

    similarity = float(max(similarities))

    uncertain = (
        confidence < CONFIDENCE_THRESHOLD
        or similarity < SIMILARITY_THRESHOLD
    )

    return {
        "complexity": prediction,
        "confidence": confidence,
        "similarity": similarity,
        "uncertain": uncertain
    }


# --------------------------------
# 4. Gemini API
# --------------------------------

def generate_gemini_answer(question):

    if not GEMINI_API_KEY:
        raise Exception("Gemini API key missing")

    response = requests.post(
        GEMINI_URL,
        headers={
            "x-goog-api-key": GEMINI_API_KEY,
            "Content-Type": "application/json"
        },
        json={
            "model": "gemini-3.5-flash-lite",
            "input": question
        },
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    answer = []

    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            for item in step.get("content", []):
                if item.get("type") == "text":
                    answer.append(item.get("text", ""))

    # Keep usage internally when the provider returns it.
    usage = data.get("usage", {})

    return "\n".join(answer), usage


# --------------------------------
# 5. Groq API
# --------------------------------

def generate_groq_answer(question):

    if not GROQ_API_KEY:
        raise Exception("Groq API key missing")

    response = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "qwen/qwen3.8-27b",
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    answer = data["choices"][0]["message"]["content"]

    usage = data.get("usage", {})

    return answer, usage


# --------------------------------
# 6. NVIDIA Nemotron through OpenRouter
# --------------------------------

def generate_nemotron_answer(question):

    if not OPENROUTER_API_KEY:
        raise Exception("OpenRouter API key missing")

    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Adaptive LLM Model Selection"
        },
        json={
            "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        timeout=(20, 300)
    )

    response.raise_for_status()

    data = response.json()

    answer = data["choices"][0]["message"]["content"]

    usage = data.get("usage", {})

    return answer, usage


# --------------------------------
# 7. Model configuration
# --------------------------------

models = {
    "Simple": {
        "name": "Gemini 3.5 Flash Lite",
        "function": generate_gemini_answer
    },
    "Moderate": {
        "name": "Groq Qwen 3.8 27B",
        "function": generate_groq_answer
    },
    "Complex": {
        "name": "NVIDIA Nemotron 3 Ultra",
        "function": generate_nemotron_answer
    }
}


# --------------------------------
# 8. Cost calculation
# --------------------------------

def calculate_cost(model, usage):

    pricing = MODEL_PRICING.get(model)

    if not pricing or not usage:
        return None

    input_tokens = (
        usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or usage.get("total_input_tokens")
    )

    output_tokens = (
        usage.get("output_tokens")
        or usage.get("completion_tokens")
        or usage.get("total_output_tokens")
    )

    if (
        input_tokens is None
        or output_tokens is None
        or pricing["input"] is None
        or pricing["output"] is None
    ):
        return None

    cost = (
        input_tokens * pricing["input"]
        + output_tokens * pricing["output"]
    ) / 1_000_000

    return cost


# --------------------------------
# 9. Adaptive routing and fallback
# --------------------------------

def generate_adaptive_answer(question, analysis):

    complexity = analysis["complexity"]

    # Uncertain queries are escalated by one level.
    # A Simple query goes to Groq, NOT directly to NVIDIA.

    if analysis["uncertain"]:

        if complexity == "Simple":
            primary = "Moderate"

        elif complexity == "Moderate":
            primary = "Complex"

        else:
            primary = "Complex"

        reason = "Uncertain query: escalated to a stronger model"

    else:
        primary = complexity
        reason = "Normal complexity-based routing"

    # Try the selected model first.
    # If it fails, try the remaining providers.

    order = [primary] + [
        category
        for category in ["Complex", "Moderate", "Simple"]
        if category != primary
    ]

    errors = []

    for attempt, category in enumerate(order):

        model = models[category]

        try:

            start = time.perf_counter()

            answer, usage = model["function"](question)

            elapsed = time.perf_counter() - start

            if not answer or not answer.strip():
                raise Exception("Empty response received")

            fallback_used = (
                category != complexity or attempt > 0
            )

            if attempt > 0:
                reason = "Primary model failed; backup model used"

            return {
                "answer": answer,
                "model": model["name"],
                "category": category,
                "time": elapsed,
                "usage": usage,
                "fallback": fallback_used,
                "reason": reason,
                "errors": errors
            }

        except Exception as e:

            errors.append(
                f"{model['name']}: {str(e)}"
            )

    raise Exception(
        "All model providers failed: " + " | ".join(errors)
    )


# --------------------------------
# 10. Streamlit webpage
# --------------------------------

st.title("Adaptive LLM Model Selection")

st.write(
    "An ML-powered system that classifies queries "
    "and selects an appropriate language model."
)

question = st.text_area(
    "Enter your question:",
    height=120
)

if st.button("Analyze Query", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Analyzing query..."):

            analysis = analyze_query(question)

        st.subheader("Query Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Complexity",
            analysis["complexity"]
        )

        col2.metric(
            "Classifier Confidence",
            f"{analysis['confidence']:.1%}"
        )

        col3.metric(
            "Semantic Similarity",
            f"{analysis['similarity']:.1%}"
        )

        if analysis["uncertain"]:

            st.warning(
                "Uncertain query detected. "
                "Escalating to a stronger model."
            )

        else:

            st.success("Classifier prediction is accepted.")

        try:

            with st.spinner("Generating answer..."):

                result = generate_adaptive_answer(
                    question,
                    analysis
                )

            # Save performance history

            history = {
                "question": question,
                "complexity": analysis["complexity"],
                "confidence": analysis["confidence"],
                "model": result["model"],
                "response_time": result["time"],
                "fallback": result["fallback"],
                "cost": calculate_cost(
                    result["model"],
                    result["usage"]
                )
            }

            pd.DataFrame([history]).to_csv(
                "performance_history.csv",
                mode="a",
                header=not os.path.exists("performance_history.csv"),
                index=False
            )

            # Performance dashboard

            st.subheader("Performance Dashboard")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Selected Model",
                result["model"]
            )

            col2.metric(
                "Response Time",
                f"{result['time']:.2f} seconds"
            )

            col3.metric(
                "Fallback Used",
                "Yes" if result["fallback"] else "No"
            )

            st.caption(result["reason"])

            # API cost

            cost = calculate_cost(
                result["model"],
                result["usage"]
            )

            if cost is not None:

                st.metric(
                    "Estimated API Cost",
                    f"${cost:.6f}"
                )

            else:

                st.info(
                    "API cost unavailable: configure verified pricing."
                )

            # Generated answer

            st.subheader("Generated Answer")

            st.write(result["answer"])

            # Quality feedback

            st.divider()

            st.subheader("Answer Quality Feedback")

            rating = st.feedback("stars")

            if rating is not None:

                feedback_row = {
                    "question": question,
                    "complexity": analysis["complexity"],
                    "model": result["model"],
                    "rating": rating + 1
                }

                pd.DataFrame([feedback_row]).to_csv(
                    "user_feedback.csv",
                    mode="a",
                    header=not os.path.exists("user_feedback.csv"),
                    index=False
                )

                st.success("Feedback saved successfully!")

            st.caption(
                "User feedback measures perceived quality. "
                "It is not a verified accuracy score."
            )

        except Exception as e:

            st.error("Unable to generate an answer.")
            st.write(str(e))
