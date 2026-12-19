
from state import SupportState

from agents.billing_agent import billing_agent_node
from agents.technical_agent import technical_agent_node
from agents.account_agent import account_agent_node
from agents.cancellation_agent import cancellation_agent_node
from agents.general_agent import general_agent_node


def agent_dispatcher_node(state: SupportState) -> dict:

    # Get the selected specialist from Router
    selected_agent = state["selected_agent"]

    # Map agent names to their Python functions
    agent_map = {
        "billing_agent": billing_agent_node,
        "technical_agent": technical_agent_node,
        "account_agent": account_agent_node,
        "cancellation_agent": cancellation_agent_node,
        "general_agent": general_agent_node
    }

    # Find the appropriate specialist function
    selected_function = agent_map.get(selected_agent)

    # Handle invalid agent selection
    if selected_function is None:
        return {
            "error": f"Unknown agent: {selected_agent}"
        }

    # Execute the selected specialist
    result = selected_function(state)

    return result
