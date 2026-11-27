"""FastAPI wrapper for the IOSA agent."""
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.iosa.agent.graph import build_graph
from src.iosa.logger import setup_logger

logger = setup_logger(__name__)

app = FastAPI(
    title="IOSA",
    description="Industrial Operations and Safety Assistant",
    version="0.2.0",
)

agent = build_graph()


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


class QueryResponse(BaseModel):
    answer: str
    route: str
    query: str
    refused: bool = False
    time_seconds: float
    sources: list[dict] = []
    sql_query: str = ""


def _initial_state(query: str) -> dict:
    return {
        "query": query,
        "rewritten_query": query,
        "retries": 0,
        "retrieved_docs": [],
        "grade": "",
        "answer": "",
        "refused": False,
        "route": "",
        "sql_result": [],
        "sql_query": "",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_agent(request: QueryRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query is empty")

    start = time.perf_counter()
    try:
        result = agent.invoke(_initial_state(query))
    except Exception:
        # Nodes already catch their own errors, so this is something
        # unexpected. Log it here, keep the details out of the response.
        logger.exception("agent failed")
        raise HTTPException(status_code=500, detail="Agent failed, see server logs")
    elapsed = round(time.perf_counter() - start, 2)

    sources = []
    if result.get("route") == "vector":
        for d in result.get("retrieved_docs", []):
            sources.append({
                "source": d["source"],
                "page": d["page_number"],
                "score": round(d["score"], 3),
            })

    return QueryResponse(
        answer=result["answer"],
        route=result["route"],
        query=query,
        refused=result.get("refused", False),
        time_seconds=elapsed,
        sources=sources,
        sql_query=result.get("sql_query", ""),
    )
