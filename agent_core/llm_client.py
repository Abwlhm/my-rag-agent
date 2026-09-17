import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.constants import TAG_NOSTREAM
from pydantic import BaseModel, Field

load_dotenv(override=True)

llm = init_chat_model(
    model=os.getenv("DeepSeek_MODEL"),
    model_provider="deepseek",
    api_key=os.getenv("DeepSeek_API_KEY"),
    base_url=os.getenv("DeepSeek_BASE_URL"),
    temperature=0.7,
    reasoning_effort="low",
    configurable_fields=("extra_body",),
    model_kwargs={"tools": []},
    extra_body={
        "thinking": {"type": "disabled"}
    },  # 关闭 DeepSeek 深度思考，让输出更简单直接
)


class RouteDecision(BaseModel):
    """路由分类结果（交给模型以结构化输出的形式填写）"""

    need_retrieve: bool = Field(
        description=(
            "true = 必须查询企业知识库才能回答（套餐、资费、政策、规则等业务事实）；"
            "false = 不需要查库（寒暄、闲聊、通用常识、写作/编程等）"
        )
    )


# 路由专用模型，做了三件事：
# 1) with_structured_output：把模型输出约束成 RouteDecision，
#    省去自己解析自由文本（模型必须回一个符合 schema 的结构化结果）。
# 2) configurable.extra_body 里关掉思考模式（thinking=disabled）：
#    deepseek-flash 默认开启思考，而思考模式不支持 function calling 所需的
#    tool_choice，会直接报 400「Thinking mode does not support this tool_choice」。
#    注意参数名必须是官方的 thinking={"type":"disabled"}；
#    百炼风格的 enable_thinking 会被官方 API 静默忽略，等于没关。
#    这样只影响路由这一次调用，主回答用的 llm 行为不变。
#    （依赖 llm_client.py 中 configurable_fields=("extra_body",)，否则覆盖不生效。）
# 3) tags=[TAG_NOSTREAM]：给这次调用打上"不推流"标签。
#    stream_mode="messages" 会把节点内所有 chat model 的 token 都推给用户，
#    带上该标签后 langgraph 不会登记这次调用，分类过程就不会混进最终答案里。
route_llm = llm.with_structured_output(RouteDecision).with_config(
    {
        "tags": [TAG_NOSTREAM],
        "configurable": {"extra_body": {"thinking": {"type": "disabled"}}},
    }
)

# 改写属于"幕后调用"，绝不能把它的输出推给用户：
# 1) tags=[TAG_NOSTREAM]：langgraph 不登记这次调用 → 不会混进回答的 token 流；
# 2) thinking=disabled：只关这一次调用的思考模式（省钱、提速；依赖 llm_client
#    里 configurable_fields=("extra_body",) 的声明，否则覆盖会被静默忽略）。
condense_llm = llm.with_config(
    {
        "tags": [TAG_NOSTREAM],
        "configurable": {"extra_body": {"thinking": {"type": "disabled"}}},
    }
)
