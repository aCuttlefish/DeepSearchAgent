from agent.llm import LLMClient
from agent.tools import build_default_registry
from agent.core import ResearchAgent

if __name__ == "__main__":
    llm = LLMClient(model="deepseek-chat")
    registry = build_default_registry(llm)
    agent = ResearchAgent(llm, registry, max_steps=8)

    query = input()
    answer = agent.run(query)
    print("\n================ 最终报告 ================\n")
    print(answer)