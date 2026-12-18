from dataclasses import dataclass


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ChatResponse:
    content: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
