import json
import httpx
from bs4 import BeautifulSoup
from typing import Callable
from duckduckgo_search import DDGS
from agent.llm import LLMClient


def web_search(query: str, max_results: int = 5) -> str:
    """执行网页搜索并返回精简的标题、链接和摘要"""
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title"),
                "url": r.get("href"),
                "snippet": r.get("body")
            })
    return json.dumps(results, ensure_ascii=False, indent=2)


def _fetch_raw_text(url: str, timeout: float = 15.0) -> str:
    """双通道抓取网页正文：优先 Jina Reader，失败则降级到本地解析"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    # 通道 1：Jina Reader（直接返回干净 Markdown）
    try:
        jina_url = f"https://r.jina.ai/{url}"
        resp = httpx.get(jina_url, headers=headers, timeout=timeout, follow_redirects=True)
        if resp.status_code == 200 and len(resp.text.strip()) > 200:
            return resp.text
    except Exception:
        pass  # 失败则静默降级到通道 2

    # 通道 2：本地 httpx + BeautifulSoup 去噪
    resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # 移除脚本、样式、导航等无关标签
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return text


def make_fetch_webpage_tool(llm: LLMClient) -> Callable:
    """工厂函数：创建一个绑定了 LLM 压缩器的网页阅读工具"""

    def fetch_webpage(url: str, focus_query: str) -> str:
        try:
            raw_text = _fetch_raw_text(url)
        except Exception as e:
            return f"Error: 无法抓取网页 {url} ({type(e).__name__}: {e})。请尝试阅读其他链接。"

        # 截断超长原文，防止单次压缩请求超出模型窗口（约 15,000 字符）
        truncated_text = raw_text[:15000]

        # 使用独立的 LLM 调用进行信息提取，避免污染主 Agent 的 messages 上下文
        extract_prompt = [
            {
                "role": "system",
                "content": "你是一个精准的信息提取器。请严格根据提供的网页原文，提取与用户关注点相关的核心事实、技术细节、方法对比或数据。不要编造原文没有的内容，字数控制在 600 字以内。"
            },
            {
                "role": "user",
                "content": f"关注点：{focus_query}\n\n网页来源：{url}\n\n网页原文：\n{truncated_text}"
            }
        ]
        summary_msg = llm.chat(extract_prompt, tools=None)
        summary = summary_msg.content or "未能从该网页提取到有效信息。"
        return f"【网页精炼笔记 | 来源: {url}】\n{summary}"

    return fetch_webpage


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def register(self, name: str, func: Callable, schema: dict):
        self._tools[name] = func
        self._schemas.append(schema)

    def get_schemas(self) -> list[dict]:
        return self._schemas

    def execute(self, name: str, arguments_json: str) -> str:
        if name not in self._tools:
            return f"Error: 工具 '{name}' 不存在。"
        try:
            args = json.loads(arguments_json)
            return str(self._tools[name](**args))
        except json.JSONDecodeError as e:
            return f"Error: 参数 JSON 解析失败 ({e})，请检查格式后重试。"
        except Exception as e:
            return f"Error: 工具执行异常 ({type(e).__name__}: {e})。"


def build_default_registry(llm: LLMClient) -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        name="web_search",
        func=web_search,
        schema={
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "使用搜索引擎查找互联网上的最新资料、技术文档或论文摘要。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词，尽量精准、简洁"},
                        "max_results": {"type": "integer", "description": "返回结果数量，默认为 5", "default": 5}
                    },
                    "required": ["query"]
                }
            }
        }
    )

    registry.register(
        name="fetch_webpage",
        func=make_fetch_webpage_tool(llm),
        schema={
            "type": "function",
            "function": {
                "name": "fetch_webpage",
                "description": "深入阅读指定 URL 的网页正文，并按关注点提取核心信息。适合在 web_search 后挑选高价值链接精读。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "要阅读的完整网页链接"},
                        "focus_query": {"type": "string", "description": "你希望从这个网页中重点提取什么信息"}
                    },
                    "required": ["url", "focus_query"]
                }
            }
        }
    )

    return registry