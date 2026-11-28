# 🤖 Adaptive LLM Model Selection

An intelligent machine learning-based system that dynamically selects the most suitable Large Language Model (LLM) based on the complexity of a user's query. The system aims to improve efficiency by routing queries to different models based on their predicted complexity.

## 🚀 Project Overview

Adaptive LLM Model Selection uses machine learning to classify user queries into Simple, Moderate, and Complex categories. Based on the classification, the system routes the query to an appropriate LLM, helping balance response quality, response time, and potential cost.

## ✨ Features

- **Query Complexity Classification** – Classifies queries into Simple, Moderate, and Complex categories.
- **Machine Learning-Based Routing** – Uses Logistic Regression to predict query complexity.
- **Semantic Embeddings** – Uses Sentence Transformers to convert queries into numerical representations.
- **Adaptive Model Selection** – Dynamically routes queries to different LLM providers.
- **Confidence Analysis** – Evaluates classifier confidence and query similarity.
- **Uncertainty Escalation** – Escalates uncertain queries to higher-tier models.
- **Fallback Mechanism** – Attempts alternative models when a selected provider fails.
- **Performance Monitoring** – Displays response time and routing information.
- **User Feedback** – Allows users to provide feedback on generated responses.

## 🏗️ System Workflow

1. User submits a query.
2. Sentence Transformer converts the query into an embedding.
3. Logistic Regression predicts query complexity.
4. The system evaluates classification confidence and similarity.
5. The routing mechanism selects the appropriate LLM.
6. The selected LLM generates a response.
7. The dashboard displays the answer and performance information.

## 🧠 Machine Learning

- **Embedding Model:** `all-MiniLM-L6-v2`
- **Algorithm:** Logistic Regression
- **Embedding Dimension:** 384
- **Classification Categories:** Simple, Moderate, Complex

## 🛠️ Tech Stack

- Python
- Streamlit
- Sentence Transformers
- Scikit-learn
- Pandas
- Joblib
- Gemini API
- Groq API
- OpenRouter API

## 🔀 Model Routing

| Query Complexity | Model Provider | Model |
|---|---|---|
| Simple | Google Gemini | Gemini 3.5 Flash Lite |
| Moderate | Groq | Qwen 3.8 27B |
| Complex | OpenRouter | NVIDIA Nemotron 3 Ultra |

*Model availability and API access may change.*

## 📸 Screenshots

<!-- Add screenshots in this section after uploading them to your repository -->

<!-- Example:
![Dashboard](screenshots/dashboard.png)
-->

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shaikasma86394-byte/adaptiveLLM.git
cd adaptiveLLM
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install streamlit sentence-transformers scikit-learn pandas joblib requests python-dotenv
```

### 5. Configure API Keys

Create a `.env` file in the project directory.

Add your API keys:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

Replace the placeholder values with your actual API keys.

**Never upload your `.env` file or expose your API keys publicly.**

### 6. Run the application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
adaptiveLLM/
│
├── app.py
├── train_classifier.py
├── classifier.pkl
├── training_reference.pkl
├── query_dataset.csv
├── test_gemini.py
├── test_groq.py
├── test_openrouter.py
├── .gitignore
└── README.md
```

## 🔮 Future Improvements

- Improve classifier accuracy with a larger and more diverse dataset.
- Integrate additional LLM providers.
- Improve routing evaluation and performance analysis.
- Implement more reliable cost estimation using verified provider pricing.
- Explore advanced machine learning approaches for query routing.

## 👩‍💻 Author

**Shaik Asma**

GitHub: [shaikasma86394-byte](https://github.com/shaikasma86394-byte)

---

⭐ If you find this project interesting, feel free to explore the repository!
