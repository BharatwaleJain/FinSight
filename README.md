# FinSight - Customer Segmentation & Personalization Agent for Retail Banking

An agent-driven system that ingests raw banking data, dynamically segments customers based on natural-language queries, generates interpretable personas, explains why each customer belongs to their segment and recommends personalized cross-sell/up-sell strategies - all through a chat interface backed by a FastAPI service.

---

## Problem Statement

A leading retail bank provides savings accounts, credit cards, personal loans, and investment services, but applies broad, one-size-fits-all marketing strategies — resulting in low customer engagement and suboptimal product adoption.

This project builds an AI-powered agent that:
- Performs automated exploratory data analysis (EDA) on customer data
- Segments customers based on behavioural and financial attributes
- Generates interpretable customer personas
- Recommends personalized banking products/strategies per segment
- Produces human-readable insights and summaries

The agent parses a user's natural-language query to extract intent and filters, then executes only the pipeline steps relevant to that query.

---

## Dataset Information

### 1. Bank Transactions Dataset

Source: [Kaggle - datasets/shivamb/bank-customer-segmentation](https://www.kaggle.com/datasets/shivamb/bank-customer-segmentation)

Placed at `datasets/raw/bank_transactions.csv`

| Column | Description |
|---|---|
| `TransactionID` | Unique transaction identifier |
| `CustomerID` | Unique customer identifier |
| `CustomerDOB` | Customer date of birth |
| `CustGender` | Customer gender |
| `CustLocation` | Customer city/location |
| `CustAccountBalance` | Account balance at time of transaction |
| `TransactionDate` | Date of transaction |
| `TransactionTime` | Time of transaction |
| `TransactionAmount (INR)` | Transaction amount in INR |

### 2. Credit Card Dataset

Source: [Kaggle - datasets/rupindersinghrana/credit-card-customer-segmentation](https://www.kaggle.com/datasets/rupindersinghrana/credit-card-customer-segmentation)

Placed at `datasets/raw/credit_card_customer_data.csv`

| Column | Description |
|---|---|
| `Sl_No` | Row index |
| `Customer Key` | Unique customer identifier |
| `Avg_Credit_Limit` | Average credit limit |
| `Total_Credit_Cards` | Number of credit cards held |
| `Total_visits_bank` | Number of in-branch visits |
| `Total_visits_online` | Number of online visits |
| `Total_calls_made` | Number of customer service calls made |

On first run, the pipeline validates the schema above, cleans both files and caches them as Parquet under `datasets/processed/` so subsequent runs skip re-cleaning.

---

## Solution Approach

The system is built as a **query-driven, dependency-resolved multi-agent pipeline** rather than a single fixed script:

1. **Plan** - A Gemini-backed planner parses the natural-language query into a structured plan: intent, target agents to run, filters, requested segmentation basis/segment names/segment count, and for conversion-style questions the source and target personas. If Gemini is unavailable, a deterministic keyword-based heuristic planner produces the same schema, so the system degrades gracefully rather than failing.
2. **Ingest & Preprocess** - Raw CSVs are validated against an expected schema, cleaned (missing values, duplicates, type coercion), and cached.
3. **Route** - A dependency-resolving router topologically expands the requested plan (e.g. recommendation implicitly requires feature_engineering → segmentation → explainability first) and executes only the necessary agents - not the full pipeline for every query.
4. **Analyze** - Each agent performs one job: feature engineering, clustering/segmentation, explainability, recommendation, querying or full EDA.
5. **Narrate** - A Groq-backed LLM turns the deterministic Python outputs into a business-language response.
6. **Serve** - Results (text response, segments CSV, plots, recommendations, explanations) are returned via FastAPI and rendered in a Streamlit chat UI.

---

## Architecture

```
                       ┌──────────────────────┐
   User Query  ─────►  │  Streamlit Chat UI   │
                       └─────────┬────────────┘
                                 │ POST /chat
                                 ▼
                       ┌──────────────────────┐
                       │   FastAPI (api.py)   │
                       └─────────┬────────────┘
                                 ▼
                       ┌──────────────────────┐
                       │     Orchestrator     │
                       └─────────┬────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │   GeminiPlanner (intent + plan)   │
                 │   (heuristic keyword fallback)    │
                 └───────────────┬───────────────────┘
                                 ▼
                    requires user intevention?
                      │ yes            │ no
                      ▼                ▼
                     Ask        ┌──────────────────┐
                  clarifying    │    DataAgent     │
                   question     │ (ingest + clean) │
                                └───────┬──────────┘
                                        ▼
                              ┌─────────────────────────┐
                              │   Router (dependency    │
                              │  resolved DAG executor) │
                              └───────────┬─────────────┘
                     ┌──────────┬─────────┼───────────┬──────────────┐
                     ▼          ▼         ▼           ▼              ▼
                 QueryAgent  EDAAgent   Feature   Segmentation  Recommendation
                     │          │        Engg        Agent          Agent
                     │          │        Agent        │              │
                     │          │         │           ▼              │
                     │          │         │      Explainability      │
                     │          │         │          Agent           │
                     └──────────┴─────────┼───────────┴──────────────┘
                                          ▼
                                       ReportAgent
                                          │
                                          ▼
                              ┌───────────────────────────────┐
                              │        GroqGenerator          │
                              │  business response synthesis  │
                              └───────────┬───────────────────┘
                                          ▼
                         Text response + Segments CSV + Plots +
                     Recommendations + Rxplanations returned to UI
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend / API | FastAPI, Uvicorn |
| Orchestration | Custom dependency-resolved agent router (Python) |
| Planning LLM | Google Gemini (`google-genai`), model: `gemini-3.1-flash-lite` |
| Narration LLM | Groq (`groq`), model: `llama-3.3-70b-versatile` |
| Data processing | pandas, NumPy, PyArrow (Parquet caching) |
| ML | scikit-learn (`KMeans`, `StandardScaler`, `silhouette_score`) |
| Visualization | Plotly |
| Config | python-dotenv |

---

## Project Structure

```
backend/
  api.py                     # FastAPI app and routes
  orchestrator.py            # Plans, runs the router
  router.py                  # Dependency resolved agent execution (DAG)
  state.py                   # FinSightState (shared state passed between agents)
  config.py                  # Paths, env vars, dataset locations
  llm/
    gemini.py                # GeminiPlanner (intent/plan extraction)
    groq.py                  # GroqGenerator (business response synthesis)
  agents/
    data_agent.py             # Ingestion + preprocessing
    eda_agent.py              # Automated EDA + plot generation
    feature_agent.py          # Feature engineering orchestration
    segmentation_agent.py     # Clustering, persona assignment, explainability, CSV export
    recommendation_agent.py   # Rule based recommendation
    query_agent.py            # Segment aware aggregation queries
    report_agent.py           # Full report generation
  tools/
    preprocessing.py          # Schema validation, cleaning, data quality reports
    feature_engineering.py    # Per-customer feature aggregation
    segmentation.py           # K-Means + rule-based persona assignment + evaluation
    explainability.py         # Per-customer z-score driver explanations
    recommendation.py         # Segment-profile-driven recommendation rules
    promotion.py              # Conversion candidate ranking
    query_engine.py           # Filtering + segment-aware aggregation
    eda.py                    # Missing values, statistics, outliers, correlations
    visualization.py          # Plotly chart builders
    report.py                 # Structured report assembly
frontend/
  app.py                      # Streamlit chat UI
datasets/
  raw/                        # Raw Dataset CSVs
  processed/                  # Auto Generated Cleaned Parquet Cache
output/                       # Auto Generated Segment CSV
req.txt                       # Python Dependencies
```

---

## Setup

### Clone Repository
```bash
git clone https://github.com/BharatwaleJain/FinSight.git
cd FinSight
```

### Setup Virtual Environment
```bash
git clone https://github.com/BharatwaleJain/FinSight.git
cd FinSight
python -m venv venv
venv/bin/activate
```

### Install Dependencies
```bash
pip install -r req.txt
```

### Configure Environment Variables
Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your-google-api-key
GROQ_API_KEY=your-groq-api-key
GEMINI_MODEL=gemini-3.1-flash-lite
GROQ_MODEL=llama-3.3-70b-versatile
API_BASE=http://localhost:8000
SESSION_ID=streamlit-session-id
```

### Run Backend Server
```bash
uvicorn backend.api:app --reload
```
API available at: `http://localhost:8000`

### Run Frontend Application
```bash
streamlit run frontend/app.py
```
UI available at: `http://localhost:8501`