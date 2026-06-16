from langchain_core.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pydantic import BaseModel, Field
import operator
from typing import Annotated, TypedDict
from pprint import pprint
from langsmith import Client
from langchain_core.tracers.context import collect_runs

load_dotenv()

NUM_SUBQUESTIONS = 3

class State(TypedDict):
    question: str
    subquestions: list[str] = Field(default_factory=list)
    findings: Annotated[list[dict], operator.add] = Field(default_factory=list)
    report: str = ""

class WorkerState(TypedDict):
    subquestion: str

class Plan(BaseModel):
    subquestions: list[str] = Field(
        description=f"Exactly {NUM_SUBQUESTIONS} focused, non-overlapping sub-questions."
    )

class Orchestrator:
    def __init__(self, model):
        self.model = model
        self.planner_model = model.with_structured_output(Plan)
    
    def plan(self, state: State) -> dict:
        result = self.planner_model.invoke(
            [HumanMessage(
                content=f"""Break this research question into exactly {NUM_SUBQUESTIONS} focused, \
                non-overlapping sub-questions that together help answer it.

                Question: {state['question']}"""
            )]
        )
        return {"subquestions": result.subquestions}
    
    def synthesize(self, state: State) -> dict:
        blocks = "\n\n".join(
            f"Sub-question: {f['subquestion']}\nFindings: {f['summary']}"
            for f in state["findings"]
        )

        prompt = f"""Original question: {state['question']}\n
        Findings for each sub-question:\n\n{blocks}\n
        Write a clear, well-organized answer to the original question using only \
        these findings. Note any gaps or disagreements between them.
        """

        result = self.model.invoke([HumanMessage(content=prompt)])
        return {"report": result.content}

class SubAgent:
    def __init__(self, model, search_tool):
        self.model = model
        self.search = search_tool
    
    def research(self, state: WorkerState) -> dict:
        subquestion = state["subquestion"]

        raw = self.search.invoke({"query": subquestion})
        results = raw.get("results", []) if isinstance(raw, dict) else raw
        sources = "\n\n".join(
            f"[{i}] {r.get('title', '')} ({r.get('url', '')})\n{r.get('content', '')}"
            for i, r in enumerate(results, 1)
        )
        prompt = (
            f"Sub-question: {subquestion}\n\n"
            f"Search results:\n{sources}\n\n"
            "Using only these results, write a short factual summary "
            "(3-5 sentences) answering the sub-question."
        )
        summary = self.model.invoke(prompt).content
        return {"findings": [{"subquestion": subquestion, "summary": summary}]}
    

def assign_workers(state: State) -> list[Send]:
    return [Send("research", WorkerState(subquestion=sq)) for sq in state["subquestions"]]

def build_graph(orchestrator: Orchestrator, subagent: SubAgent):
    graph = StateGraph(State)
    graph.add_node("plan", orchestrator.plan)
    graph.add_node("research", subagent.research)
    graph.add_node("synthesize", orchestrator.synthesize)
 
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", assign_workers, ["research"])
    graph.add_edge("research", "synthesize")
    graph.add_edge("synthesize", END)
 
    return graph.compile()

if __name__ == "__main__":
    model = ChatAnthropic(model="claude-haiku-4-5", temperature=0.0)
    orchestrator = Orchestrator(model)
    subagent = SubAgent(model, TavilySearch(max_results=3))
    graph = build_graph(orchestrator, subagent)

    client = Client()
 
    question = "What are the main tradeoffs between REST and GraphQL APIs?"

    with collect_runs() as cb:
        result = graph.invoke(
            {
                "question": question,
                "subquestions": [],
                "findings": [],
                "report": ""
            },
            config={"tags": ["research-agent"], "metadata": {"question_type": "comparison"}},
        )
        run_id = cb.traced_runs[0].id

    empty = [f for f in result["findings"] if not f["summary"].strip()]
    client.create_feedback(run_id=run_id,trace_id=run_id, key="all_subagents_answered", score=int(not empty))

    fb = list(client.list_feedback(run_ids=[run_id]))
    print("*" * 60)
    print(fb)
    print("*" * 60)
 
    print("=" * 60)
    pprint(result["report"])
    print("=" * 60)