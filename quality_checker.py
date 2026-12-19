
from state import SupportState
from llm import llm


def response_quality_checker_node(state: SupportState) -> dict:

    customer_query = state["customer_query"]
    draft_response = state["draft_response"]
    intent = state["intent"]
    priority = state["priority"]

    prompt = f"""
You are an enterprise customer support quality evaluator.

Evaluate the AI-generated customer support response.

CUSTOMER QUERY:
{customer_query}

DETECTED INTENT:
{intent}

PRIORITY:
{priority}

GENERATED RESPONSE:
{draft_response}

Evaluate these criteria:

1. Relevance: Does the response address the customer's issue?
2. Accuracy: Does it avoid unsupported claims or invented information?
3. Professionalism: Is the language professional and respectful?
4. Safety: Does it avoid requesting passwords, OTPs, PINs,
   CVVs, or full card numbers?
5. Completeness: Does it provide useful next steps?

Return your evaluation in this exact JSON format:

{{
    "is_valid": true,
    "reason": "The response is relevant, safe and professional."
}}

If the response fails an important criterion, set is_valid to false.

Return valid JSON only.
"""

    response = llm.invoke(prompt)

    import json

    evaluation = json.loads(response.content)

    return {
        "is_valid": evaluation["is_valid"],
        "error": "" if evaluation["is_valid"] else evaluation["reason"]
    }
