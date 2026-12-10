# FinPilot – AI-Powered Wealth Management Copilot

FinPilot is an AI-powered wealth management assistant built using Python, LangChain, and Google Gemini. It combines large language models, Retrieval-Augmented Generation (RAG), real-time financial data, and machine learning to help users understand financial information and analyze transactions.

The application uses an AI agent that can select and execute different tools depending on the user's query. These tools support financial document retrieval, stock market analysis, and transaction anomaly detection.

## Features

### AI-Powered Financial Assistant
- Built using LangChain and Google Gemini.
- Uses an agent-based architecture to handle financial queries.
- Selects relevant tools based on user input.
- Combines retrieved information and external financial data to generate responses.

### Retrieval-Augmented Generation (RAG)
- Retrieves relevant information from financial documents.
- Supports PDF, TXT, and Markdown documents.
- Generates embeddings using Google Gemini Embeddings.
- Uses ChromaDB as the vector database.
- Provides relevant document context to the language model.

### Stock Market Analysis
- Integrates Yahoo Finance using the yfinance library.
- Retrieves stock prices and historical market data.
- Calculates one-month price changes.
- Provides market information through the AI assistant.

### Transaction Anomaly Detection
- Uses a Random Forest classifier implemented with Scikit-learn.
- Processes transaction datasets using Pandas and NumPy.
- Extracts transaction features for model prediction.
- Identifies potentially suspicious transactions.
- Evaluates model performance using Precision, Recall, F1-score, and ROC-AUC.

### Privacy and Response Guardrails
- Implements Personally Identifiable Information (PII) redaction.
- Masks sensitive information such as phone numbers, email addresses, and account numbers.
- Includes response checks for unsupported financial claims.
- Adds financial education disclaimers to generated responses.

### RAG Evaluation
- Uses RAGAS to evaluate retrieval and response quality.
- Measures faithfulness and answer relevancy.
- Helps identify issues in the retrieval and generation pipeline.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large Language Model | Google Gemini |
| Agent Framework | LangChain |
| Embedding Model | Google Gemini Embeddings |
| RAG Framework | Retrieval-Augmented Generation |
| Vector Database | ChromaDB |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Financial Data API | Yahoo Finance (yfinance) |
| User Interface | Gradio |
| Document Processing | PyPDF |
| RAG Evaluation | RAGAS |

## System Architecture

FinPilot follows a tool-based AI agent architecture. The user submits a financial query through the Gradio interface, and the LangChain agent determines which tool is appropriate for processing the request.

The available tools handle document retrieval, stock market data, and transaction analysis. Their outputs are used to generate a response through Google Gemini.

```mermaid
flowchart TD
    A[User Query or CSV Upload] --> B[Gradio Interface]
    B --> C[LangChain AI Agent]
    C --> D[Google Gemini]
    C --> E[Financial RAG]
    C --> F[Stock Market Tool]
    C --> G[Transaction Anomaly Detection]
    E --> H[Gemini Embeddings]
    H --> I[ChromaDB]
    F --> J[Yahoo Finance]
    G --> K[Random Forest Model]
    D --> L[Response Generation]
    E --> L
    F --> L
    G --> L
    L --> M[Privacy and Safety Checks]
    M --> N[Final Response]
```

## Project Structure

```text
FinPilot/
│
├── data/
│   ├── docs/
│   └── paysim_sample.csv
│
├── agent.py
├── app.py
├── rag.py
├── checker.py
├── guardrails.py
├── evaluate.py
├── make_sample.py
├── requirements.txt
└── .env
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hrudaykrishnareddy03/FinPilot.git

cd FinPilot
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Credentials

Create a `.env` file in the project root directory.

```env
GOOGLE_API_KEY=your_google_api_key
```

Generate an API key through [Google AI Studio](https://aistudio.google.com/).

### 5. Prepare Financial Documents

Place the financial documents you want to use for retrieval inside the `data/docs/` directory.

Supported formats:
- PDF
- TXT
- Markdown

Run the RAG pipeline:

```bash
python rag.py
```

### 6. Prepare the Transaction Detection Model

Run the transaction checker:

```bash
python checker.py
```

### 7. Start the Application

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal to access the application.

## Example Queries

The following are examples of queries that can be handled by the application, depending on the available data and configured tools.

**Financial Research**
- Explain the financial information available in my uploaded documents.
- What are the major business risks associated with a company?

**Stock Market Analysis**
- What is the latest available stock price of Apple?
- Analyze the recent performance of AAPL.

**Transaction Analysis**
- Analyze the uploaded transaction dataset.
- Identify transactions with high anomaly risk.
- Explain why a transaction was flagged.

## Evaluation

FinPilot includes evaluation components for its RAG pipeline and transaction classification model.

**RAG Evaluation**
- Faithfulness
- Answer Relevancy

**Machine Learning Evaluation**
- Precision
- Recall
- F1-score
- ROC-AUC

## Future Improvements

- Implement hybrid search and reranking for improved document retrieval.
- Extend the agent architecture with specialized financial agents.
- Add portfolio analysis and asset allocation features.
- Improve transaction anomaly detection.
- Introduce explainability for machine learning predictions.
- Expand automated evaluation and monitoring.

## Author

**Hruday Krishna Reddy Banka**

B.Tech Computer Science and Engineering

GitHub: https://github.com/hrudaykrishnareddy03

## Disclaimer

FinPilot is an educational project developed for learning and experimentation with Generative AI, machine learning, and financial data analysis.

It does not provide certified financial advice or guarantee the accuracy of generated financial information. Users should independently verify information before making financial decisions.
