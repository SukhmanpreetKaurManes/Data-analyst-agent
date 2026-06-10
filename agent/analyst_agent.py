from langchain_groq import ChatGroq
from langchain_core.messages import ToolMessage, AIMessage
from agent.tools import (get_dataframe_info, run_pandas_query,
                         get_statistics, auto_generate_chart, clean_data)
from dotenv import load_dotenv
import os

load_dotenv()

TOOLS = [get_dataframe_info, run_pandas_query,
         get_statistics, auto_generate_chart, clean_data]
TOOL_MAP = {t.name: t for t in TOOLS}


def build_agent():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    ).bind_tools(TOOLS)

    # Separate LLM without tools for final answer generation
    plain_llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    class SimpleAgent:
        def _is_thinking_aloud(self, text: str) -> bool:
            """Detect when model is narrating instead of acting."""
            phrases = [
                "i need to call",
                "i will call",
                "i should call",
                "let me call",
                "i'll call",
                "i need to use",
                "i will use",
                "i should use",
                "let me use",
                "i'll use",
                "i need to get",
                "let me get",
                "i will get",
                "i'll get",
                "first, i",
                "firstly, i",
                "to answer this",
                "to find this",
                "i can use",
                "i would use",
            ]
            lower = text.lower().strip()
            return any(lower.startswith(p) or f". {p}" in lower
                       for p in phrases)

        def invoke(self, inputs: dict) -> dict:
            messages = [
                {
                    "role": "system",
                    "content": """You are a data analyst. Answer questions about the loaded pandas DataFrame using your tools.

CRITICAL RULES:
- NEVER say "I need to call", "I will call", "Let me call" or describe what you are about to do.
- NEVER narrate your thinking. Just USE the tool immediately and silently.
- ALWAYS call the tool first, then give the answer based on the result.
- Give short, direct answers with the actual numbers.

TOOL USAGE:
- Any question about the data → call get_dataframe_info first if you don't know the structure
- Any calculation → call run_pandas_query with df as variable
- Any column stats → call get_statistics
- Any visual question (show/plot/trend/compare/distribution) → call auto_generate_chart
- Any cleaning request (clean/fix/nulls/duplicates) → call clean_data

EXAMPLES:
User: "how many columns?" → call get_dataframe_info → answer "There are X columns: col1, col2..."
User: "total revenue?" → call run_pandas_query → answer "Total revenue is ₹X"
User: "show sales by region" → call auto_generate_chart → show chart + answer"""
                },
                {"role": "user", "content": inputs["input"]}
            ]

            tool_results_collected = []
            last_response = None

            for iteration in range(8):
                try:
                    response = llm.invoke(messages)
                except Exception as e:
                    err = str(e)
                    if "tool_use_failed" in err or "Failed to call a function" in err:
                        # Retry as plain chat with collected tool results
                        return self._plain_answer(
                            plain_llm, inputs["input"], tool_results_collected
                        )
                    return {"output": f"Error: {err}"}

                last_response = response
                messages.append(response)

                has_tool_calls = bool(response.tool_calls)
                has_content = bool(
                    response.content and response.content.strip()
                )

                # Model is thinking aloud instead of acting — force tool call
                if has_content and not has_tool_calls:
                    if self._is_thinking_aloud(response.content):
                        # Give it a nudge
                        messages.append({
                            "role": "user",
                            "content": "Stop describing. Call the tool now and give me the answer."
                        })
                        continue

                # No tool calls and not thinking aloud — this is the final answer
                if not has_tool_calls:
                    # If we have tool results but model gave a bad answer, regenerate
                    if tool_results_collected and (
                        not has_content or self._is_thinking_aloud(response.content)
                    ):
                        return self._plain_answer(
                            plain_llm, inputs["input"], tool_results_collected
                        )
                    return {"output": response.content}

                # Execute tool calls
                for tc in response.tool_calls:
                    tool_fn = TOOL_MAP.get(tc["name"])
                    try:
                        result = (tool_fn.invoke(tc["args"])
                                  if tool_fn else "Tool not found.")
                    except Exception as e:
                        result = f"Tool error: {e}"

                    tool_results_collected.append({
                        "tool": tc["name"],
                        "result": str(result)
                    })

                    messages.append(ToolMessage(
                        content=str(result),
                        tool_call_id=tc["id"]
                    ))

            # Fallback — use collected tool results to generate answer
            if tool_results_collected:
                return self._plain_answer(
                    plain_llm, inputs["input"], tool_results_collected
                )

            return {
                "output": last_response.content if last_response
                else "Could not complete analysis."
            }

        def _plain_answer(self, plain_llm, question: str,
                          tool_results: list) -> dict:
            """Generate a clean answer using collected tool results."""
            context = "\n\n".join(
                f"Tool: {r['tool']}\nResult:\n{r['result']}"
                for r in tool_results
            )
            prompt = f"""You are a data analyst. Answer this question directly using the data below.

Question: {question}

Data from tools:
{context}

Rules:
- Give a direct, specific answer with actual numbers
- Do not mention tools or how you got the data
- Be concise — 1 to 3 sentences max unless a detailed breakdown is needed"""

            response = plain_llm.invoke([
                {"role": "user", "content": prompt}
            ])
            return {"output": response.content}

    return SimpleAgent()