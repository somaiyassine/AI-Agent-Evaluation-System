from pydantic import BaseModel, Field


# snake_case on purpose: the class name becomes the tool name, and gpt-oss on Groq
# lowercases names like "Answer", which Groq then rejects as an unknown tool.
class reply_to_customer(BaseModel):
    """Send the final reply to the customer. Every reply must go through this tool."""
    answer:str = Field(description="the answer that is needed for the user question")
    conversation:bool = Field(description="This is an indicator to know if the conversation" \
    "should still continue or no. if the agent has made the decision about the refund this should be False" \
    "if the conversation still need more talk then it's True", default=True)

class PurchaseItem(BaseModel):
    name: str = Field(description="name of the item puchased")