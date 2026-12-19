
from typing import TypedDict


class SupportState(TypedDict):

    # Customer information
    customer_id: str
    conversation_id: str

    # Customer message
    customer_query: str
    conversation_history: list[dict[str, str]]

    # AI classification
    intent: str
    sentiment: str
    priority: str

    # Routing information
    selected_agent: str

    # Agent response
    response: str
    draft_response: str

    # Response quality control
    is_valid: bool
    retry_count: int

    # Human escalation
    requires_human: bool

    # Ticket management
    ticket_id: str
    ticket_status: str
    ticket_summary: str

    # Error handling
    error: str
