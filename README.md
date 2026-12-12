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

## Supported models

| `family` | Models | Text it reads |
|---|---|---|
| `hermes` | Qwen 2.5, Qwen 3, Hermes | `<tool_call>{json}</tool_call>` |
| `qwen3_coder` | Qwen3-Coder, Qwen3.5 | `<function=name><parameter=key>` |
| `llama3_json` | Llama 3.1 to 3.3 | `{"name": ..., "parameters": ...}` |
| `mistral` | Mistral, Devstral | `[TOOL_CALLS]name[ARGS]{json}` |
| `gemma4` | Gemma 4 | `<\|tool_call>call:name{...}<tool_call\|>` |
| `harmony` | gpt-oss | `<\|channel\|>commentary to=functions.name` |

The family is guessed from the markers. Name it yourself when you know the model: `parse(text, family="gemma4")`. Llama 3 often writes plain JSON with no marker, so always name that one.

## Pass your tools

```python
parse(text, tools=tools)
```

With your OpenAI tool definitions, calls to unknown tools are dropped with a warning, and text such as `"3"` becomes the type your schema asks for. Qwen3-Coder writes every argument as text, so it needs this most.

## Use it from the shell

```bash
tool-call-parser output.txt --tools tools.json
some-model | tool-call-parser --family hermes
```

Exit codes: `0` ok, `1` parsed with warnings, `2` bad input.

## Quoted text is not a call

A model can write about `<tool_call>` without meaning to call anything, and a web page it reads can contain one. Markers inside code blocks, inline code or the model's reasoning are never turned into calls. The library only parses. It never runs a tool.

## Limits

It reads complete output, not a stream. The formats follow public model templates. A fine-tuned model can write something different.

## License

MIT
