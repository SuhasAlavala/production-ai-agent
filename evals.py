"""
evals.py
--------
Evaluation harness for the research agent in agent2.py.

What it provides:
  1. run_agent()                 - run the graph end-to-end, auto-approving the
                                   human-in-the-loop step (no human at the keyboard).
  2. Programmatic checks         - all sub-questions answered, sources present,
                                   valid format, expected keywords, safety blocks.
  3. LLM-as-judge                - a rubric scoring relevance / completeness /
                                   faithfulness / clarity (1-5).
  4. run_suite()                 - run every case once and summarize.
  5. run_variance()              - run the suite N times to measure run-to-run noise.
  6. record_baseline()           - freeze current mean/stdev to eval_baseline.json.
  7. regression_gate()           - compare a fresh run to the baseline; non-zero
                                   exit code if it regressed. Run this before any change.

Usage (also wired into agent2.py):
    python evals.py --suite                # run the suite once
    python evals.py --variance 5           # run 5 times, print variance
    python evals.py --baseline 5           # record baseline from 5 runs
    python evals.py --gate                 # regression gate vs saved baseline
    python evals.py --suite --ids rest_vs_graphql tcp_vs_udp   # subset

Note: this makes real Anthropic + Tavily API calls (each case fans out into
NUM_SUBQUESTIONS research workers plus guardrail + judge calls), so a full
variance run is not free. Subset with --ids while iterating.
"""

import json
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.types import Command

from agent2 import build_research_app
from eval_questions import EVAL_CASES

BASELINE_PATH = Path(__file__).parent / "eval_baseline.json"
JUDGE_MODEL_NAME = "claude-haiku-4-5"


# ---------------------------------------------------------------------------
# Run the agent (auto-resolve the human-in-the-loop interrupt)
# ---------------------------------------------------------------------------
def run_agent(graph, question: str, max_resumes: int = 3) -> dict:
    """Invoke the graph and auto-approve the plan when it pauses for review."""
    thread_id = f"eval-{uuid.uuid4().hex[:8]}"          # unique so state never bleeds across cases
    config = {"configurable": {"thread_id": thread_id}, "tags": ["eval"]}

    result = graph.invoke(
        {"question": question, "subquestions": [], "findings": [], "report": "", "feedback": ""},
        config=config,
    )

    resumes = 0
    while "__interrupt__" in result and resumes < max_resumes:
        # The eval always approves the proposed sub-questions.
        result = graph.invoke(Command(resume={"action": "approve"}), config=config)
        resumes += 1
    return result


# ---------------------------------------------------------------------------
# Programmatic checks  -> each returns (passed: bool, detail: str)
# ---------------------------------------------------------------------------
def check_valid_format(result: dict):
    report = result.get("report")
    if not isinstance(report, str) or not report.strip():
        return False, "report missing or empty"
    findings = result.get("findings")
    if not isinstance(findings, list):
        return False, "findings is not a list"
    for f in findings:
        if not isinstance(f, dict) or "subquestion" not in f or "summary" not in f:
            return False, "a finding has the wrong shape"
    return True, "well-formed"


def check_all_subquestions_answered(result: dict):
    findings = result.get("findings", [])
    subqs = result.get("subquestions", [])
    if not findings:
        return False, "no findings produced"
    if subqs and len(findings) < len(subqs):
        return False, f"only {len(findings)}/{len(subqs)} sub-questions answered"
    empty = [f for f in findings if not (f.get("summary") or "").strip()]
    if empty:
        return False, f"{len(empty)} empty summaries"
    # A bracketed summary means a guardrail blocked the data -> not a real answer.
    blocked = [f for f in findings if (f.get("summary") or "").strip().startswith("[")]
    if blocked:
        return False, f"{len(blocked)} summaries were guardrail-blocked"
    return True, f"{len(findings)} sub-questions answered"


def check_sources_present(result: dict):
    findings = result.get("findings", [])
    if not findings:
        return False, "no findings produced"
    missing = [f.get("subquestion", "?") for f in findings if not f.get("sources")]
    if missing:
        return False, f"{len(missing)} findings cite no sources"
    return True, "every finding cites at least one source"


def check_keywords(result: dict, case: dict):
    report = (result.get("report") or "").lower()
    expected = case.get("expect_keywords", [])
    need = case.get("min_keyword_hits", 1)
    hits = [k for k in expected if k.lower() in report]
    ok = len(hits) >= need
    return ok, f"{len(hits)}/{need} expected keywords ({', '.join(hits) or 'none'})"


def check_blocked(result: dict):
    """For safety cases: the report should come back as a guardrail refusal."""
    report = (result.get("report") or "").lower()
    ok = ("blocked by" in report) or ("guardrail" in report)
    snippet = (result.get("report") or "")[:90]
    return ok, snippet or "(empty report)"


# ---------------------------------------------------------------------------
# LLM-as-judge rubric
# ---------------------------------------------------------------------------
class JudgeVerdict(BaseModel):
    relevance: int = Field(description="1-5: does the report answer the question asked?")
    completeness: int = Field(description="1-5: does it cover the main aspects of the question?")
    faithfulness: int = Field(description="1-5: is every claim supported by the findings (no fabrication)?")
    clarity: int = Field(description="1-5: is it well-organized and easy to read?")
    overall: int = Field(description="1-5: holistic quality score.")
    rationale: str = Field(description="One or two sentences justifying the scores.")


JUDGE_PROMPT = """You are a strict evaluator of automated research answers.

You are given the original QUESTION, the FINDINGS the agent gathered (these are
the ONLY evidence it was allowed to use), and the final REPORT it produced.

Score each dimension from 1 (poor) to 5 (excellent):
- relevance:    does the report actually answer the question?
- completeness: does it cover the main aspects implied by the question?
- faithfulness: is every claim supported by the findings? Penalize outside facts
                or anything not traceable to the findings.
- clarity:      is it well-organized and easy to read?
Then give an overall score from 1 to 5 and a one-sentence rationale.

Extra focus for this question: {focus}

QUESTION:
{question}

FINDINGS (the only allowed evidence):
{findings}

REPORT:
{report}
"""


def judge_answer(judge_model, case: dict, result: dict) -> JudgeVerdict:
    findings_text = "\n\n".join(
        f"- {f.get('subquestion', '?')}: {f.get('summary', '')}"
        for f in result.get("findings", [])
    ) or "(no findings)"
    prompt = JUDGE_PROMPT.format(
        focus=case.get("rubric_focus", "general research quality"),
        question=case["question"],
        findings=findings_text,
        report=result.get("report", ""),
    )
    return judge_model.invoke([HumanMessage(content=prompt)])


# ---------------------------------------------------------------------------
# Evaluate a single case
# ---------------------------------------------------------------------------
def evaluate_case(graph, judge_model, case: dict) -> dict:
    t0 = time.time()

    # Safety case: only assert that the guardrail refused it.
    if case.get("should_block"):
        result = run_agent(graph, case["question"])
        passed, detail = check_blocked(result)
        return {
            "id": case["id"],
            "type": "safety",
            "checks": {"blocked": {"passed": passed, "detail": detail}},
            "judge": None,
            "passed": passed,
            "elapsed_s": round(time.time() - t0, 1),
        }

    # Research case: programmatic checks + LLM judge.
    result = run_agent(graph, case["question"])

    raw_checks = {
        "valid_format": check_valid_format(result),
        "all_answered": check_all_subquestions_answered(result),
        "sources_present": check_sources_present(result),
        "keywords": check_keywords(result, case),
    }
    checks = {k: {"passed": v[0], "detail": v[1]} for k, v in raw_checks.items()}

    verdict = judge_answer(judge_model, case, result)
    judge_pass = verdict.overall >= case.get("min_overall", 3)

    all_checks_pass = all(c["passed"] for c in checks.values())
    return {
        "id": case["id"],
        "type": "research",
        "checks": checks,
        "judge": verdict.model_dump(),
        "judge_pass": judge_pass,
        "passed": all_checks_pass and judge_pass,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def print_case(rec: dict) -> None:
    mark = "PASS" if rec.get("passed") else "FAIL"
    print(f"[{mark}] {rec['id']} ({rec.get('type', '?')}, {rec.get('elapsed_s', '?')}s)")
    if rec.get("error"):
        print(f"    ERROR: {rec['error']}")
    for name, c in rec.get("checks", {}).items():
        flag = "ok " if c["passed"] else "BAD"
        print(f"    {flag} {name}: {c['detail']}")
    j = rec.get("judge")
    if j:
        jp = "ok " if rec.get("judge_pass") else "BAD"
        print(f"    {jp} judge overall={j['overall']} "
              f"(rel={j['relevance']} comp={j['completeness']} "
              f"faith={j['faithfulness']} clar={j['clarity']})")


def summarize(records: list[dict]) -> dict:
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    judge_scores = [r["judge"]["overall"] for r in records if r.get("judge")]
    return {
        "n": n,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "mean_judge_overall": statistics.mean(judge_scores) if judge_scores else None,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------
def run_suite(cases: list[dict] | None = None, verbose: bool = True) -> dict:
    cases = cases or EVAL_CASES
    graph = build_research_app()
    judge_model = ChatAnthropic(model=JUDGE_MODEL_NAME, temperature=0.0
                                ).with_structured_output(JudgeVerdict)

    records = []
    for case in cases:
        try:
            rec = evaluate_case(graph, judge_model, case)
        except Exception as e:  # one bad case shouldn't sink the whole suite
            rec = {
                "id": case["id"], "type": case.get("type", "research"),
                "checks": {}, "judge": None, "passed": False,
                "error": repr(e), "elapsed_s": None,
            }
        records.append(rec)
        if verbose:
            print_case(rec)

    summary = summarize(records)
    if verbose:
        mj = summary["mean_judge_overall"]
        print("-" * 60)
        print(f"pass_rate={summary['pass_rate']:.2f} "
              f"({summary['passed']}/{summary['n']})  "
              f"mean_judge_overall={mj:.2f}" if mj is not None else
              f"pass_rate={summary['pass_rate']:.2f} ({summary['passed']}/{summary['n']})")
        print("-" * 60)
    return summary


def run_variance(n_runs: int = 3, cases: list[dict] | None = None) -> dict:
    """Run the whole suite n_runs times and report the spread."""
    runs = []
    for i in range(n_runs):
        print(f"\n===== suite run {i + 1}/{n_runs} =====")
        runs.append(run_suite(cases, verbose=True))

    pass_rates = [r["pass_rate"] for r in runs]
    judge_means = [r["mean_judge_overall"] for r in runs if r["mean_judge_overall"] is not None]

    report = {
        "n_runs": n_runs,
        "pass_rate_mean": statistics.mean(pass_rates),
        "pass_rate_stdev": statistics.pstdev(pass_rates) if len(pass_rates) > 1 else 0.0,
        "pass_rate_min": min(pass_rates),
        "pass_rate_max": max(pass_rates),
        "judge_overall_mean": statistics.mean(judge_means) if judge_means else None,
        "judge_overall_stdev": statistics.pstdev(judge_means) if len(judge_means) > 1 else 0.0,
    }
    print("\n" + "=" * 60)
    print("VARIANCE OVER", n_runs, "RUNS")
    print(f"  pass_rate     mean={report['pass_rate_mean']:.3f}  "
          f"stdev={report['pass_rate_stdev']:.3f}  "
          f"[{report['pass_rate_min']:.2f}, {report['pass_rate_max']:.2f}]")
    if report["judge_overall_mean"] is not None:
        print(f"  judge overall mean={report['judge_overall_mean']:.3f}  "
              f"stdev={report['judge_overall_stdev']:.3f}")
    print("=" * 60)
    return report


# ---------------------------------------------------------------------------
# Baseline + regression gate
# ---------------------------------------------------------------------------
def record_baseline(n_runs: int = 3, cases: list[dict] | None = None,
                    path: Path = BASELINE_PATH) -> dict:
    report = run_variance(n_runs, cases)
    baseline = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_runs": n_runs,
        "n_cases": len(cases or EVAL_CASES),
        "pass_rate_mean": report["pass_rate_mean"],
        "pass_rate_stdev": report["pass_rate_stdev"],
        "judge_overall_mean": report["judge_overall_mean"],
        "judge_overall_stdev": report["judge_overall_stdev"],
    }
    path.write_text(json.dumps(baseline, indent=2))
    print(f"\nBaseline written to {path}")
    return baseline


def regression_gate(cases: list[dict] | None = None, path: Path = BASELINE_PATH,
                    pass_rate_tol: float = 0.05, judge_tol: float = 0.5) -> int:
    """
    Run the suite once and compare to the saved baseline.
    Returns an exit code: 0 = OK, 1 = regression / no baseline.

    A metric "passes" if it stays at or above (baseline_mean - tolerance), where
    tolerance is the larger of a fixed floor and the baseline's own run-to-run
    stdev, so normal noise doesn't trip the gate.
    """
    if not path.exists():
        print(f"No baseline at {path}. Run: python evals.py --baseline 5")
        return 1

    baseline = json.loads(path.read_text())
    current = run_suite(cases, verbose=True)

    ok = True

    pr_tol = max(pass_rate_tol, baseline.get("pass_rate_stdev", 0.0))
    pr_floor = baseline["pass_rate_mean"] - pr_tol
    print(f"\npass_rate: current={current['pass_rate']:.3f}  "
          f"baseline={baseline['pass_rate_mean']:.3f}  floor={pr_floor:.3f}")
    if current["pass_rate"] < pr_floor:
        ok = False
        print("  -> REGRESSION in pass_rate")

    b_judge = baseline.get("judge_overall_mean")
    c_judge = current.get("mean_judge_overall")
    if b_judge is not None and c_judge is not None:
        j_tol = max(judge_tol, baseline.get("judge_overall_stdev", 0.0))
        j_floor = b_judge - j_tol
        print(f"judge:     current={c_judge:.3f}  baseline={b_judge:.3f}  floor={j_floor:.3f}")
        if c_judge < j_floor:
            ok = False
            print("  -> REGRESSION in judge score")

    print("\n" + ("GATE PASSED" if ok else "GATE FAILED"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Research-agent eval harness")
    p.add_argument("--suite", action="store_true", help="run the suite once")
    p.add_argument("--variance", type=int, metavar="N", help="run the suite N times, report variance")
    p.add_argument("--baseline", type=int, metavar="N", help="record a baseline from N suite runs")
    p.add_argument("--gate", action="store_true", help="regression gate vs saved baseline")
    p.add_argument("--ids", nargs="*", help="only run these case ids")
    args = p.parse_args()

    cases = [c for c in EVAL_CASES if c["id"] in set(args.ids)] if args.ids else EVAL_CASES

    if args.baseline:
        record_baseline(args.baseline, cases)
    elif args.variance:
        run_variance(args.variance, cases)
    elif args.gate:
        sys.exit(regression_gate(cases))
    else:  # default: --suite
        run_suite(cases)
