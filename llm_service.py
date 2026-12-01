from llm_client import LlmClient
from sqlite_message_store import SQLiteMessageStore
from prompts import get_role_instructions

MAX_CONTEXT_CHARS = 12000
RESERVED_OUTPUT_CHARS = 30
MAX_STORED_HISTORY_CHARS = 10000


def build_messages(
    history: list[dict[str, str]],
    question: str,
    role: str = "Python老师"
) -> list[dict[str, str]]:

    messages = [
        {
            "role": "system",
            "content": get_role_instructions(role)
        }
    ]

    messages.extend(history)
    messages.append({
        "role": "user",
        "content": question
    })

    return messages


def trim_history_by_chars(
    history: list[dict[str, str]],
    max_chars: int
) -> list[dict[str, str]]:

    result = []
    chars = 0

    for i in range(len(history) - 1, 0, -2):
        pair_chars = (
            len(history[i - 1]["content"])
            + len(history[i]["content"])
        )

        if chars + pair_chars > max_chars:
            break

        chars += pair_chars
        result = history[i - 1:i + 1] + result

    return result


def chat_once(
    client: LlmClient,
    question: str,
    history: list[dict[str, str]],
    role: str = "Python老师"
) -> str:

    messages = build_messages(history, question, role)
    answer = client.ask_messages(messages)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    return answer

def chat_multi(
    session_id: str,
    question: str,
    role: str,
    client: LlmClient,
    store: SQLiteMessageStore
) -> str:

    history = store.get_recent_messages(session_id,10)

    used_chars = len(get_role_instructions(role)) + len(question)

    available_chars = max(
        0,
        MAX_CONTEXT_CHARS - used_chars - RESERVED_OUTPUT_CHARS
    )

    history = trim_history_by_chars(history, available_chars)

    answer = chat_once(client, question, history, role)

    # saved_history = trim_history_by_chars(
    #     history,
    #     MAX_STORED_HISTORY_CHARS
    # )

    store.save_turn(session_id,question,answer)
    return answer
