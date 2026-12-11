"""Script offline API replies; import FakeTransport in tests or dry runs."""

import copy
from collections import deque


class FakeTransport:
    """Return (status, headers, body) tuples, body dicts, or raise exceptions.

    The client calls send(url, body). Bodies may also be raw JSON strings.
    This fake never reads credentials or opens a network connection.
    """

    def __init__(self, replies):
        self.replies = deque(replies)
        self.requests = []

    def send(self, url, body):
        self.requests.append({"url": url, "body": copy.deepcopy(body)})
        if not self.replies:
            raise AssertionError("FakeTransport has no scripted replies left")
        reply = self.replies.popleft()
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, dict):
            return 200, {"x-request-id": f"fake-request-{len(self.requests)}"}, copy.deepcopy(reply)
        return copy.deepcopy(reply)


def make_fake_chat_body(text, finish_reason="stop", *,
                        model="gpt-4.1-mini-2025-04-14", input_tokens=30,
                        output_tokens=12, cached_input_tokens=0, reasoning_tokens=0,
                        response_id="chatcmpl-fake"):
    return {
        "id": response_id, "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                  "total_tokens": input_tokens + output_tokens,
                  "prompt_tokens_details": {"cached_tokens": cached_input_tokens},
                  "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}},
    }


def make_fake_responses_body(text, status="completed", *, reasoning_summary=None,
                             reasoning_tokens=0, model="gpt-5.6-luna",
                             input_tokens=30, output_tokens=12, cached_input_tokens=0,
                             encrypted_content=None, incomplete_reason=None,
                             response_id="resp-fake"):
    output = []
    if reasoning_summary is not None or encrypted_content is not None or reasoning_tokens:
        summary = [] if reasoning_summary is None else [
            {"type": "summary_text", "text": reasoning_summary}]
        item = {"type": "reasoning", "id": "rs-fake", "summary": summary}
        if encrypted_content is not None:
            item["encrypted_content"] = encrypted_content
        output.append(item)
    if text is not None:
        output.append({"type": "message", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": text, "annotations": []}]})
    return {
        "id": response_id, "object": "response", "model": model, "status": status,
        "output": output,
        "incomplete_details": {"reason": incomplete_reason or "max_output_tokens"}
        if status == "incomplete" else None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                  "total_tokens": input_tokens + output_tokens,
                  "input_tokens_details": {"cached_tokens": cached_input_tokens},
                  "output_tokens_details": {"reasoning_tokens": reasoning_tokens}},
    }
