from agent.llm import LLMClient
from agent.tools import ToolRegistry

SYSTEM_PROMPT = """你是一个严谨的深度研究助手。
工作流程：
1. 先使用 web_search 检索相关资料。
2. 不要只依赖搜索摘要，请从中挑选 2~3 个最具权威性或技术深度的链接，调用 fetch_webpage 进行精读。
3. 综合所有精读笔记，输出结构清晰、有技术深度的研究报告，并附上参考链接。"""


class ResearchAgent:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, max_steps: int = 6):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps

    def run(self, user_query: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]

        for step in range(1, self.max_steps + 1):
            print(f"\n[Step {step}/{self.max_steps}] 思考中...")
            msg = self.llm.chat(messages, tools=self.registry.get_schemas())

            # 1. 如果模型没有调用工具，说明它认为信息已足够，直接返回最终答案
            if not msg.tool_calls:
                print("[Done] 生成最终回答。")
                return msg.content or ""

            # 2. 必须把模型包含 tool_calls 的原始回复加入历史记录
            messages.append(msg.model_dump(exclude_none=True))

            # 3. 依次执行模型请求的所有工具，并将结果以 role="tool" 写回上下文
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments
                print(f"  -> 调用工具: {func_name}({func_args})")

                observation = self.registry.execute(func_name, func_args)
                print(f"  <- 返回长度: {len(observation)} 字符")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": observation
                })

        # --- 跳出 for 循环，说明达到了 max_steps 仍未主动结束 ---
        print("\n[Fallback] 达到最大步数限制，禁用工具并强制生成最终报告...")
        messages.append({
            "role": "user",
            "content": "已达到最大搜索步数限制。请停止继续搜索，立刻根据以上已经收集到的所有资料，整理并输出最终的研究报告。如果某些方面信息不足，请如实说明。"
        })
        
        # 关键：不传 tools（即 tools=None），从协议层保证模型只能输出文本
        final_msg = self.llm.chat(messages, tools=None)
        return final_msg.content or "未能生成总结。"
        return "已达到最大推理步数限制，未能完成总结。请尝试缩小问题范围。"