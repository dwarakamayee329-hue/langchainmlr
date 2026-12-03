import os
from typing import TypedDict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END


# ==================================================
# 1. FASTAPI AND GEMINI INITIALIZATION
# ==================================================

app = FastAPI(title="Verilog HDL Generator")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    google_api_key=api_key,
    temperature=0.2,
)


# ==================================================
# 2. LANGGRAPH STATE
# ==================================================

class CrewState(TypedDict):
    question: str
    code: str
    test_cases: str
    report: str


# ==================================================
# 3. DEVELOPER NODE
# ==================================================

def real_time_developer(state: CrewState):
    prompt = f"""
You are an expert Digital Design Engineer and Verilog HDL Programmer.

Generate Verilog HDL code for this requirement.

Rules:
1. Generate Verilog HDL, NOT Python.
2. Use Verilog-2001 syntax.
3. Include a module declaration and correct input/output ports.
4. Use correct digital logic and synthesizable code.
5. Include a testbench only if requested.
6. Briefly explain the design.

User requirement:
{state["question"]}

Return the design description, complete Verilog HDL code,
and a brief working explanation.
"""
    response = llm.invoke(prompt)
    content = response.content

    if isinstance(content, list):
        code = "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        )
    else:
        code = str(content)

    return {"code": code}


# ==================================================
# 4. TESTER NODE
# ==================================================

def real_time_tester(state: CrewState):
    prompt = f"""
You are a Verilog verification engineer.

Generate 3 to 5 test scenarios for this digital design:
{state["question"]}

Include:
1. Normal input conditions.
2. Boundary conditions.
3. Expected outputs.
4. Edge cases.

Return the test scenarios as a numbered list.
"""
    response = llm.invoke(prompt)
    content = response.content

    if isinstance(content, list):
        test_cases = "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        )
    else:
        test_cases = str(content)

    return {"test_cases": test_cases}


# ==================================================
# 5. MANAGER NODE
# ==================================================

def manager_decision_node(state: CrewState):
    report = f"""
TESTING REPORT
==============

TEST SCENARIOS:
{state["test_cases"]}

TESTING STATUS:
Verilog HDL code generated successfully.
Test scenarios generated successfully.

Note: Actual HDL compilation and simulation have not been performed.

FINAL ANSWER
============

{state["code"]}
"""
    return {"report": report}


# ==================================================
# 6. LANGGRAPH WORKFLOW
# ==================================================

workflow = StateGraph(CrewState)

workflow.add_node("developer", real_time_developer)
workflow.add_node("tester", real_time_tester)
workflow.add_node("manager", manager_decision_node)

workflow.add_edge(START, "developer")
workflow.add_edge("developer", "tester")
workflow.add_edge("tester", "manager")
workflow.add_edge("manager", END)

rt_app = workflow.compile()


# ==================================================
# 7. API REQUEST MODEL
# ==================================================

class QuestionRequest(BaseModel):
    question: str


# ==================================================
# 8. API ENDPOINT
# ==================================================

@app.post("/agent/")
async def generate_answer(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a digital logic question.",
        )

    try:
        result = rt_app.invoke(
            {
                "question": question,
                "code": "",
                "test_cases": "",
                "report": "",
            }
        )

        return {
            "question": question,
            "report": result["report"],
            "verilog_code": result["code"],
            "test_scenarios": result["test_cases"],
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ==================================================
# 9. PLAYGROUND WEB PAGE
# ==================================================

@app.get("/playground", response_class=HTMLResponse)
async def playground():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Verilog HDL Generator</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f2f4f8;
            padding: 30px;
            color: #202938;
        }
        .container {
            max-width: 850px;
            margin: auto;
            background: white;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 3px 14px rgba(0,0,0,0.08);
        }
        h1 { text-align: center; color: #243b64; }
        textarea {
            width: 100%;
            min-height: 120px;
            padding: 12px;
            box-sizing: border-box;
            font-size: 16px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
        }
        button {
            margin-top: 12px;
            padding: 12px 22px;
            background: #2457a7;
            color: white;
            border: 0;
            border-radius: 6px;
            cursor: pointer;
            font-size: 15px;
        }
        button:disabled { opacity: 0.6; cursor: wait; }
        pre {
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            background: #f1f3f6;
            padding: 15px;
            border-radius: 6px;
        }
        #status { margin-top: 14px; }
        .section-title { margin-top: 24px; color: #243b64; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Verilog HDL Generator</h1>
        <p>Enter your digital logic design question:</p>

        <textarea id="question"
            placeholder="Example: Write Verilog code for Full Adder using dataflow modeling."></textarea>

        <button id="generateButton" onclick="generateCode()">
            Generate Verilog Code
        </button>

        <p id="status" role="status"></p>
        <div id="result"></div>
    </div>

    <script>
        async function generateCode() {
            const question = document.getElementById("question").value.trim();
            const status = document.getElementById("status");
            const result = document.getElementById("result");
            const button = document.getElementById("generateButton");

            if (!question) {
                status.textContent = "Please enter a question.";
                return;
            }

            button.disabled = true;
            status.textContent = "Generating Verilog HDL code. Please wait...";
            result.replaceChildren();

            try {
                const response = await fetch("/agent/", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({question})
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || "Generation failed.");
                }

                status.textContent = "Generation completed successfully.";

                const heading = document.createElement("h2");
                heading.className = "section-title";
                heading.textContent = "Testing Report";

                const report = document.createElement("pre");
                report.textContent = data.report;

                result.append(heading, report);
            } catch (error) {
                status.textContent = "Error: " + error.message;
            } finally {
                button.disabled = false;
            }
        }
    </script>
</body>
</html>
"""


# ==================================================
# 10. HOME AND HEALTH ENDPOINTS
# ==================================================

@app.get("/")
async def home():
    return RedirectResponse(url="/playground")


@app.get("/health")
async def health():
    return {"status": "running"}
