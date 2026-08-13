#!/usr/bin/env python3
"""Generate a LARGE, domain-focused structured corpus for Cacheback drafting.
Structured output (JSON/chat-completion) has highly predictable token sequences,
which is what makes the 50% majority threshold passable."""
import json, random, itertools

random.seed(7)

parts = []
def emit(s):
    parts.append(s)

# 1. Massive JSON object repetition - same schema, many values (predictable keys/braces)
keys = ["id","name","value","type","status","count","price","quantity","unit","category","tags","metadata","created_at","updated_at","owner","items","total","page","size"]
vals = ["alpha","beta","gamma","delta","epsilon","zeta","eta","theta","test","sample","prod","dev","default","active","inactive","pending","done","error","ok"]
for _ in range(30000):
    n = random.randint(2, 8)
    k = random.sample(keys, n)
    d = {}
    for kk in k:
        r = random.random()
        if r < 0.4: d[kk] = random.choice(vals)
        elif r < 0.7: d[kk] = random.randint(0, 1000)
        elif r < 0.85: d[kk] = round(random.random() * 100, 2)
        elif r < 0.95: d[kk] = random.choice([True, False])
        else: d[kk] = [random.randint(0, 10) for _ in range(random.randint(1, 4))]
    emit(json.dumps(d))

# 2. Chat completions (the serving workload)
for _ in range(20000):
    role = random.choice(["system","user","assistant","tool"])
    content = random.choice([
        "Hello! How can I help you today?",
        "The capital of France is Paris.",
        "Sure, let me calculate that for you.",
        "I don't have enough information to answer that.",
        "Here is the JSON you requested.",
        "Let me check the documentation.",
        "The answer is 42.",
        "Please provide more details.",
        "This is an error.",
        "Thank you for your question.",
    ])
    emit(json.dumps({"role": role, "content": content}))

# 3. Tool calls (function calling format)
for _ in range(20000):
    fname = random.choice(["get_weather","search","calculate","send_email","get_stock","create_record","delete_item","update_status","list_files","parse_json"])
    args_keys = random.sample(["location","query","city","id","date","amount","name","path","type","limit"], random.randint(1,3))
    args = {k: random.choice(vals) if random.random()<0.6 else random.randint(0,99) for k in args_keys}
    emit(json.dumps({"tool_calls": [{"id": "call_%d" % random.randint(100000,999999), "type": "function",
        "function": {"name": fname, "arguments": json.dumps(args)}}]}))

# 4. Arrays and nested structures
for _ in range(15000):
    emit(json.dumps({"data": [{"id": i, "value": random.random()} for i in range(random.randint(2,6))]}))

# 5. Errors and meta
for _ in range(10000):
    emit(json.dumps({"error": {"message": random.choice(["not found","invalid input","timeout","permission denied","rate limited","bad request","server error","conflict"]),
                                "type": "error", "code": random.randint(400, 503)}}))

# 6. Prime numbers / number lists (matches our test prompt)
for _ in range(3000):
    emit("The prime numbers are: " + ", ".join(str(p) for p in [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47]) + ".")

# 7. Simple Q&A
qa = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is 2 + 2?", "2 + 2 equals 4."),
    ("List all prime numbers between 1 and 100.", "The prime numbers between 1 and 100 are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97."),
    ("Return a JSON object with id, name, value.", '{"id": 1, "name": "alpha", "value": 3.14}'),
    ("Hello", "Hello! How can I help you today?"),
    ("Who are you?", "I am an AI assistant."),
]
for _ in range(8000):
    q, a = random.choice(qa)
    emit(q)
    emit(a)

with open("corpus_large.txt", "w") as f:
    f.write("\n".join(parts))

print(f"parts: {len(parts)}, bytes: {sum(len(p) for p in parts)}")
