from dataclasses import dataclass


@dataclass
class AgentResult:
    agent: str
    status: str
    output: str


class BaseAgent:
    name = "base"

    def run(self, task: str) -> AgentResult:
        raise NotImplementedError
