"""Offline tests for the tool invoker (no network): the LLM is stubbed."""
import json
import llm, tools
from llm import LLMResponse

CODE = "def get_user(conn, uid):\n    q = 'SELECT * FROM users WHERE id=' + uid\n    return conn.execute(q)"
ARGS = {"file": "db.py", "functions": [{"name": "get_user", "start_line": 10, "end_line": 12, "code": CODE}]}

def fake_detector(replies):
    it = iter(replies)
    return lambda messages, **kw: LLMResponse(content=next(it), model="stub")

# 1. happy path, reply wrapped in code fences
llm.chat = fake_detector(['```json\n{"findings":[{"function":"get_user","vulnerabilities":[{"type":"sql_injection","line_numbers":[11,12]}]}]}\n```'])
r = tools.registry.invoke("detect_vulnerabilities", json.dumps(ARGS))
assert r["findings"][0]["vulnerabilities"][0]["type"] == "sql_injection", r
print("1 ok  valid call      ->", json.dumps(r))

# 2. model breaks contract once (line out of range), then corrects itself
llm.chat = fake_detector([
  '{"findings":[{"function":"get_user","vulnerabilities":[{"type":"sql_injection","line_numbers":[99]}]}]}',
  '{"findings":[{"function":"get_user","vulnerabilities":[{"type":"sql_injection","line_numbers":[11]}]}]}'])
r = tools.registry.invoke("detect_vulnerabilities", ARGS)
assert r["findings"][0]["vulnerabilities"][0]["line_numbers"] == [11], r
print("2 ok  self-corrected  ->", json.dumps(r))

# 3. bad input / unknown tool come back as errors, never exceptions
r = tools.registry.invoke("detect_vulnerabilities", '{"file":"x.py"}'); assert "error" in r; print("3 ok  bad input       ->", r)
r = tools.registry.invoke("nope", "{}"); assert "error" in r; print("4 ok  unknown tool    ->", r)

# 5. full loop: model calls the tool, gets the result, then answers
llm.chat = fake_detector(['{"findings":[{"function":"get_user","vulnerabilities":[{"type":"sql_injection","line_numbers":[11]}]}]}'])
script = iter([
  LLMResponse(content="", model="s", tool_calls=[{"id":"c1","type":"function","function":{"name":"detect_vulnerabilities","arguments":json.dumps(ARGS)}}],
              message={"role":"assistant","content":None,"tool_calls":[{"id":"c1"}]}),
  LLMResponse(content="get_user has a SQL injection on line 11.", model="s")])
seen = []
def chat_fn(messages, **kw):
    seen.append([m["role"] for m in messages]); return next(script)
print("5 ok  loop            ->", tools.run_with_tools("Is get_user safe?", tools.registry, chat_fn=chat_fn), seen)
