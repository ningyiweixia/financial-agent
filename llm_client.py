from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    AuthenticationError,
    RateLimitError,
    APIStatusError
)
from prompts import get_role_instructions


class LlmClient:
    def __init__(self, api_key: str | None):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=20
        )

    def _request_raw(self,**kwargs):
        try:
            response = self.client.responses.create(
                model="deepseek-flash",
                **kwargs
            )
            return response

        except APITimeoutError as e:
            raise RuntimeError("请求超时") from e
        except APIConnectionError as e:
            raise RuntimeError("连接错误") from e
        except AuthenticationError as e:
            raise RuntimeError("认证失败") from e
        except RateLimitError as e:
            raise RuntimeError("速率受限") from e
        except APIStatusError as e:
            raise RuntimeError("其他HTTP状态错误") from e

    def _request(self, **kwargs) -> str:
        response = self._request_raw(**kwargs)
        return response.output_text

    def ask_with_tools(self,question:str,tools,instructions:str|None=None) :
        response = self._request_raw(
            input=question,
            tools=tools,
            tool_choice='auto',
            instructions=instructions
        )
        return response  # Pydantic 模型对象

    def ask(self, question: str, role: str = "Python老师") -> str:
        return self._request(
            instructions=get_role_instructions(role),
            input=question
        )

    def ask_messages(self, messages: list[dict[str, str]]) -> str:
        return self._request(input=messages)

    def continue_after_tools(
            self,
            question: str,
            first_response,
            tool_outputs: list[dict],
            instructions: str|None = None,
    ) :
        # exclude 不包含什么
        response_items=[item.model_dump(exclude_none=True) for item in first_response.output]
        input_items = (
                [{"role": "user", "content": question}]
                + response_items
                + tool_outputs
        )
        output = self._request(input=input_items,instructions=instructions)
        return output
