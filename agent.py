import shutil
from pathlib import Path
import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import Tool
from langchain_google_genai import ChatGoogleGenerativeAI
from rag import get_retriever
from checker import flag_transactions
from guardrails import make_safe
from dotenv import load_dotenv
load_dotenv()

import shutil


llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
retriever = get_retriever()
UPLOAD_PATH = "data/_current_upload.csv"     # where the redacted upload is staged

def market_data(ticker: str) -> str:                    # Tool 1 - yfinance
    import time
    import yfinance as yf
    symbol = ticker.strip().upper().lstrip("$")
    hist = None
    for attempt in range(3):                            # Yahoo fails intermittently
        try:
            hist = yf.Ticker(symbol).history(period="1mo")
            if not hist.empty:
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    if hist is None or hist.empty:
        return (f"Live market data for {symbol} is temporarily unavailable. "
                "Tell the user the price could not be fetched right now; do not guess a price.")
    price, month_ago = hist["Close"].iloc[-1], hist["Close"].iloc[0]
    change = (price - month_ago) / month_ago * 100
    return f"{symbol}: price ${price:.2f}, 1-month change {change:+.1f}%."

def research(query: str) -> str:                        # Tool 2 — RAG
    hits = retriever.invoke(query)
    return "\n\n".join(f"[source] {d.page_content}" for d in hits) or "No relevant documents."

def check_uploaded(_input: str) -> str:                 # Tool 3 — transaction checker
    if not Path(UPLOAD_PATH).exists():
        return "No transactions were uploaded for this question."
    flagged = flag_transactions(pd.read_csv(UPLOAD_PATH))
    if flagged.empty:
        return "No suspicious transactions found."
    return "Suspicious transactions:\n" + flagged.to_string(index=False)

TOOLS = [
    Tool(name="MarketData", func=market_data,
         description="Get live price and 1-month trend for a stock ticker like AAPL."),
    Tool(name="Research", func=research,
     description="Search the finance document library (Apple's annual report and investing guides) "
                 "for business facts, risk factors and investing concepts. Use for any company question."),
    Tool(name="CheckTransactions", func=check_uploaded,
         description="Scan the user's uploaded transactions for suspicious activity."),
]

SYSTEM_PROMPT = (
    "You are FinPilot, a wealth-management assistant.  "
    "For any question about a stock or company, ALWAYS call both MarketData "
    "(convert company names to tickers, e.g. Apple -> AAPL) and Research before answering. "
    "If the user mentions transactions, also call CheckTransactions. "
    "Base your answer on the tool results, mention specific risks or facts from the "
    "Research results, say when information is missing, be concise, "
    "and never promise a specific return."
)

agent = create_agent(llm, TOOLS, system_prompt=SYSTEM_PROMPT)

def run_advisor(question: str, csv_path: str | None = None) -> str:
    """The one function app.py calls: stage upload -> run agent -> apply guardrail."""
    if csv_path:
        shutil.copyfile(csv_path, UPLOAD_PATH)
    else:
        Path(UPLOAD_PATH).unlink(missing_ok=True)   # never reuse a previous upload

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = result["messages"][-1].text

    # Grounding check: did the agent actually consult the library? Read the real
    # Research tool output from the message history instead of guessing.
    sources = [m.content for m in result["messages"]
               if getattr(m, "name", "") == "Research" and "No relevant" not in m.content]
    return make_safe(answer, sources)