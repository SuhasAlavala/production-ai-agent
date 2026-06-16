# app.py — HTTP wrapper around the research agent

from fastapi import FastAPI
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch

# Reuse the agent code you already wrote in step2.py
from step2 import Orchestrator, SubAgent, build_graph

app = FastAPI(title="Research Agent API")

# Build the graph ONCE when the server starts (not on every request).
model = ChatAnthropic(model="claude-haiku-4-5", temperature=0.0)
orchestrator = Orchestrator(model)
subagent = SubAgent(model, TavilySearch(max_results=3))
graph = build_graph(orchestrator, subagent)


# ---- Request / response shapes ----
class ResearchRequest(BaseModel):
    question: str


class ResearchResponse(BaseModel):
    question: str
    report: str


# ---- Endpoints ----
@app.get("/health")
def health():
    """Quick check that the server is alive."""
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest):
    """Run the full research agent on a question and return the report."""
    result = graph.invoke({
        "question": req.question,
        "subquestions": [],
        "findings": [],
        "report": "",
    })
    return ResearchResponse(question=req.question, report=result["report"])