#!/usr/bin/env python3
import json, random, sys

random.seed(42)

chat_templates = [
    """<|open|>message role="user"<|sep|>What is the capital of France?<|close|>message<|sep|><|end_of_msg|>""",
    """<|open|>message role="user"<|sep|>Summarize the meeting notes<|close|>message<|sep|><|end_of_msg|>""",
    """<|open|>message role="assistant"<|sep|><|open|>think<|sep|>The user asks about the capital of France. France's capital is Paris.<|close|>think<|sep|><|open|>response<|sep|>The capital of France is Paris.<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>""",
]

json_objects = [
    {"id": "chatcmpl-123", "object": "chat.completion", "created": 1677652288, "model": "kimi-k3", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello world"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
    {"choices": [{"index": 0, "text": "The prime numbers are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29", "logprobs": None, "finish_reason": "length"}], "created": 1677652288, "id": "cmpl-123", "model": "kimi-k3", "object": "text_completion", "usage": {"completion_tokens": 10, "prompt_tokens": 5, "total_tokens": 15}},
    {"tool_calls": [{"id": "call_abc123", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"San Francisco\", \"unit\": \"celsius\"}"}}], "content": None, "role": "assistant"},
]

error_objects = [
    {"error": {"message": "The model produced invalid JSON", "type": "invalid_request_error", "param": None, "code": None}},
    {"detail": "Not found", "status": 404, "title": "Not Found"},
]

code_snippets = [
    """def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n""",
    """for i in range(10):\n    print(i**2)\n""",
    """async def main():\n    result = await client.chat.completions.create(\n        model="kimi-k3",\n        messages=[{"role": "user", "content": "hi"}]\n    )\n    print(result.choices[0].message.content)\n""",
]

def gen_chat():
    role = random.choice(["user", "assistant"])
    content = random.choice(["Hello", "Tell me about yourself", "Solve this math problem", "Write a haiku", "Explain quantum computing", "List the planets"])
    return json.dumps({"role": role, "content": content})

with open("corpus_synthetic.jsonl", "w") as f:
    for _ in range(2000):
        obj = random.choice(json_objects)
        f.write(json.dumps(obj) + "\n")
    for _ in range(1000):
        f.write(json.dumps(random.choice(error_objects)) + "\n")
    for _ in range(500):
        f.write(gen_chat() + "\n")
    for _ in range(300):
        f.write(json.dumps({"id": random.randint(1, 10000), "name": random.choice(["alpha", "beta", "gamma"]), "value": random.random() * 100}) + "\n")

with open("corpus_code.txt", "w") as f:
    for _ in range(500):
        f.write(random.choice(code_snippets) + "\n")

print("synthetic corpus written")
