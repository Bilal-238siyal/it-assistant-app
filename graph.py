import os
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt


from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    problem: str                    # what the user reported
    diagnosis: str                  # category chosen by the LLM
    attempted_solutions: list[str]  # never suggested twice
    attempt_count: int
    status: str                     # diagnosed / proposed / failed / resolved / no_solution / escalated
    response: str                   # final message

MAX_ATTEMPTS = 3

KNOWLEDGE_BASE = {
    "internet_not_working": ["Restart router", "Check cable or Wi-Fi connection", "Run the network troubleshooter"],
    "slow_computer": ["Check memory usage", "Disable unneeded startup programs", "Run a malware scan"],
    "application_crashing": ["Update application", "Restart the computer", "Reinstall the application"],
    "login_failure": ["Reset password", "Check Caps Lock and username", "Clear saved credentials"],
    "disk_full": ["Remove temporary files", "Empty the recycle bin", "Uninstall unused programs"],
}

import re
API_KEY = os.getenv("GROQ_API_KEY")

def classify(problem: str) -> str:
    if API_KEY:
        from groq import Groq
        prompt = ("Classify the IT problem. Reply with exactly one label: "
                  + ", ".join(KNOWLEDGE_BASE) + ", unknown.")
        text = Groq(api_key=API_KEY, timeout=30).chat.completions.create(
            model="openai/gpt-oss-120b", temperature=0,
            messages=[{"role": "system", "content": prompt},
                      {"role": "user", "content": problem}],
        ).choices[0].message.content
        label = (text or "").strip().lower()
    else:
        rules = {"internet_not_working": r"internet|wi-?fi|network",
                 "slow_computer": r"slow", "application_crashing": r"crash",
                 "login_failure": r"log ?in|password|sign ?in", "disk_full": r"disk|storage"}
        label = next((k for k, p in rules.items() if re.search(p, problem, re.I)), "unknown")
    return label if label in KNOWLEDGE_BASE else "unknown"

def diagnose(state: State):
    try:
        label = classify(state["problem"])
    except Exception as e:
        print("  [LLM error]", type(e).__name__)
        label = "unknown"
    print(f"  diagnose -> {label}")
    return {"diagnosis": label, "status": "diagnosed"}

def search_solution(state: State):
    tried = state["attempted_solutions"]
    new = [s for s in KNOWLEDGE_BASE.get(state["diagnosis"], []) if s not in tried]
    if not new:
        print("  search_solution -> nothing new found")
        return {"status": "no_solution"}
    print(f"  search_solution -> attempt {state['attempt_count'] + 1}: {new[0]}")
    return {"attempted_solutions": tried + [new[0]],
            "attempt_count": state["attempt_count"] + 1, "status": "proposed"}

def verify(state: State):
    if state["status"] == "no_solution":
        return {}
    # pause the graph until the user answers
    solved = interrupt(state["attempted_solutions"][-1])
    return {"status": "resolved" if solved else "failed"}

def final_response(state: State):
    if state["status"] == "resolved":
        return {"response": f"Resolved using: {state['attempted_solutions'][-1]}"}
    tried = ", ".join(state["attempted_solutions"]) or "none available"
    return {"status": "escalated",
            "response": f"Please contact IT support. Solutions tried: {tried}."}

def route_after_verify(state: State) -> str:
    if state["status"] in ("resolved", "no_solution") or state["attempt_count"] >= MAX_ATTEMPTS:
        return "final_response"
    return "search_solution"

builder = StateGraph(State)
for node in (diagnose, search_solution, verify, final_response):
    builder.add_node(node.__name__, node)
builder.add_edge(START, "diagnose")
builder.add_edge("diagnose", "search_solution")
builder.add_edge("search_solution", "verify")
builder.add_conditional_edges("verify", route_after_verify, ["search_solution", "final_response"])
builder.add_edge("final_response", END)
graph = builder.compile(checkpointer=InMemorySaver())
