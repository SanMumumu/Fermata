"""Shared training/inference serialization for the public, persistent Python tool."""
from fermata.paths import FERMATA_ROOT
import json
from pathlib import Path
import re

CATALOG=FERMATA_ROOT/'configs/public_tools.json'

def compact_system(system, program_encoding=None):
    if isinstance(system,list):
        system='\n'.join(p['text'] for p in system if p.get('type')=='text')
    task=re.search(r'\*\*Task:\s*(.+?)\*\*',system,re.I)
    if not task:raise ValueError('Cannot locate the public task instruction')
    specs=json.loads(CATALOG.read_text())
    instructions='Return a brief plan and a single <tool_call>{"name":"python","arguments":{"input":"Python source"}}</tool_call>. '
    if program_encoding is not None:
        form={'raw':'a single fenced Python code block', 'xml':'one <tool_call> JSON envelope with a python function and an input string'}[program_encoding]
        instructions=f'Return {form}. Put your brief reasoning in Python comments, followed by the executable cell. '
    return ('Operate the simulated Franka Panda with the public Python tool. '
            'Use the attached camera observations and measured receipts. Python variables persist. '
            'Use robot functions or their bare names. image(path) displays a public camera image. '
            'Use robot.finish() after checking the result. TASK.md and help(robot.function) contain full specifications.\n'
            +instructions+'Wait for the result before making another decision.\nTask: '+task.group(1).strip()+
            '\nRobot API signatures:\n'+'\n'.join(specs))

def xml_target(message):
    reason=message.get('reasoning_content') or ''
    visible=message.get('content') or ''
    pieces=[p for p in (reason,visible) if isinstance(p,str) and p.strip()]
    for call in message.get('tool_calls',[]):
        fn=call['function']
        args=fn['arguments'] if isinstance(fn['arguments'],dict) else json.loads(fn['arguments'])
        pieces.append('<tool_call>'+json.dumps({'name':fn['name'],'arguments':args},ensure_ascii=False)+'</tool_call>')
    return '\n'.join(pieces)

def xml_action(text):
    m=re.search(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)
    if m:
        try:
            obj=json.loads(m.group(1))
            if obj.get('name')=='python' and isinstance(obj['arguments'].get('input'),str):
                return text[:m.start()].strip(),obj['arguments']['input']
        except (KeyError,ValueError,TypeError,AttributeError):
            pass
    return None
