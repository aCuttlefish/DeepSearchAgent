import os
from openai import OpenAI

class LLMClient:
    def __init__(self, model: str = "deepseek-chat"):
        api_key = os.environ.get("COMMONSENSE_API_KEY")
        if not api_key:
            raise ValueError("未找到环境变量 COMMONSENSE_API_KEY，请先检查配置。")
        
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.model = model

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,  # 研究类任务需要低温度，减少发散和幻觉
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message