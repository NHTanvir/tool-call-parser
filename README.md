# tool-call-parser

`tool-call-parser` is a zero-dependency Python library that parses raw local LLM output into OpenAI `tool_calls`.

Ollama, llama.cpp, LM Studio and vLLM sometimes hand you the model's tool call as plain text:

```text
<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>
```

This library turns that text into the message shape your code expects:

```python
from tool_call_parser import parse

result = parse(text)
result.tool_calls
# [{"id": "call_0", "type": "function",
#   "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]
result.content             # the text around the calls
result.reasoning_content   # what the model wrote in <think>
```

## Install

```bash
pip install git+https://github.com/NHTanvir/tool-call-parser
```

Python 3.11+, no dependencies.

## Quoted text is not a call

A model can write about `<tool_call>` without meaning to call anything, and a web page it reads can contain one. Markers inside code blocks, inline code or the model's reasoning are never turned into calls. The library only parses. It never runs a tool.

## License

MIT
