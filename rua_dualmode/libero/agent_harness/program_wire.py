"""Lossless model-side serializations of the same persistent CaPtain Python cell."""
import json

PYTHON_OPEN = '```python\n'
PYTHON_CLOSE = '\n```'
XML_OPEN = '<tool_call>{"name":"python","arguments":{"input":"'
XML_CLOSE = '</tool_call>'


def program_from_message(message):
    """Keep teacher reasoning as inert comments and retain the exact executable source."""
    calls = message.get('tool_calls') or []
    if len(calls) != 1 or calls[0]['function']['name'] != 'python':
        raise ValueError('Expected exactly one Python cell')
    arguments = calls[0]['function']['arguments']
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    code = arguments['input']
    if not isinstance(code, str):
        raise ValueError('The Python input must be a string')
    comments = []
    for field in ('reasoning_content', 'content'):
        text = message.get(field)
        if isinstance(text, str) and text.strip():
            comments.extend('# ' + line for line in text.splitlines())
    return '\n'.join([*comments, code]) if comments else code


def opening(encoding):
    return {'raw': PYTHON_OPEN, 'xml': XML_OPEN}[encoding]


def ending(encoding):
    return {'raw': PYTHON_CLOSE, 'xml': XML_CLOSE}[encoding]


def serialize(code, encoding):
    if encoding == 'raw':
        return PYTHON_OPEN + code + PYTHON_CLOSE
    if encoding == 'xml':
        payload = json.dumps({'name': 'python', 'arguments': {'input': code}},
                             ensure_ascii=False, separators=(',', ':'))
        return '<tool_call>' + payload + XML_CLOSE
    raise ValueError(encoding)


def deserialize(text, encoding):
    """No source editing, repairs, or selection of a different robot function."""
    if not text.startswith(opening(encoding)) or not text.endswith(ending(encoding)):
        raise ValueError('Incomplete Python tool envelope')
    if encoding == 'raw':
        return text[len(PYTHON_OPEN):-len(PYTHON_CLOSE)]
    body = json.loads(text[len('<tool_call>'):-len(XML_CLOSE)])
    if set(body) != {'name', 'arguments'} or body['name'] != 'python' or set(body['arguments']) != {'input'}:
        raise ValueError('Invalid Python function envelope')
    if not isinstance(body['arguments']['input'], str):
        raise ValueError('Invalid Python program')
    return body['arguments']['input']
