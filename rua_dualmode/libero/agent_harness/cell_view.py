"""A public, code-only view of the CaPtain persistent session, shared by SFT and inference."""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT
import base64
import io
import json
from pathlib import Path
import re
import runpy

from PIL import Image

from rua_dualmode.libero.agent_harness.contract import CATALOG
from rua_dualmode.libero.agent_harness.program_wire import serialize

ROOT = RUA_ROOT
PREAMBLE = runpy.run_path(str(CAPTAIN_ROOT / 'sft/data/normalize/stdlib.py'))['PREAMBLE']
API = '\n'.join(json.loads(CATALOG.read_text()))


def source_code(message):
    calls = message.get('tool_calls') or []
    if len(calls) != 1 or calls[0]['function']['name'] != 'python':
        return None
    args = calls[0]['function']['arguments']
    if isinstance(args, str):
        args = json.loads(args)
    code = args['input']
    return code.removeprefix(PREAMBLE).strip()


def clip(text, n):
    return text if len(text) <= n else text[:n//2] + '\n[...]\n' + text[-n//2:]


# Keep numeric values the public Python cell really printed, in their original order.
# Identical fields from separate measurement dictionaries remain separate excerpts.
_MEASURED = re.compile(
    r"""['"](?:center_m|center_xy_m|top_z_m|bottom_z_m|height_m|radius_m|extent_xy_m|"""
    r"""end_effector_position_m|end_effector_quaternion_wxyz|gripper_open_fraction|"""
    r"""xy_distance_m|object_to_destination_xy_offset_m|resting_height_consistent|"""
    r"""object_center_inside_destination_footprint|object_inside_destination_volume)['"]"""
    r"""\s*:\s*(?:\[[\d., +eE-]{1,160}\]|[-+]?[0-9][0-9.eE+-]*|True|False|true|false)""")


def measured_receipt(text, n=3200):
    if len(text)<=n:
        return text
    matches=[m.group() for m in _MEASURED.finditer(text)]
    if not matches:
        return clip(text,n)
    values=clip('\n'.join(matches),n//2)
    head=(n-len(values)-64)//2
    return text[:head]+'\n[...]\nPrinted measurement fields in order:\n'+values+'\n[...]\n'+text[-head:]


def system_prompt(instruction, api=API):
    return ('Complete the task through the persistent Python session. Return one fenced Python cell. '
               'robot, image, np, math, val(receipt), need(receipt), downq(yaw) and '
               'go(p,q,speed=0.05,mode="guarded",duration=20,angular=0.5,**kw) are available. '
               'go previews and executes your chosen end-effector pose. Read the measured results '
               'and check the goal before robot.finish().\nTask: '+instruction+'\n'+api)


def public_cells(messages, measured=False):
    system = messages[0]['content']
    if isinstance(system, list):
        system = '\n'.join(p['text'] for p in system if p['type'] == 'text')
    task = re.search(r'\*\*Task:\s*(.+?)\*\*', system, re.I)
    if task is None:
        raise ValueError('Public task missing')
    preface = system_prompt(task[1])
    history = []
    for message in messages[1:]:
        role = message['role']
        if role == 'assistant':
            code = source_code(message)
            if code:
                history.append({'role':'assistant','content':[{'type':'text','text':serialize(code,'raw')}]})
            continue
        raw = message.get('content') or ''
        parts = [{'type':'text','text':raw}] if isinstance(raw,str) else raw
        if role == 'user' and not any(p['type'] in ('image','image_url') for p in parts):
            continue
        content = []
        for part in parts:
            if part['type'] in ('image','image_url'):
                content.append(part)
            elif role == 'tool' and part['type'] == 'text':
                content.append({'type':'text','text':measured_receipt(part['text']) if measured else clip(part['text'],3200)})
        if content:
            history.append({'role':'user','content':content})
    # Keep the first teacher cell (often defines variables), the initial user image when
    # recent, and recent decisions/feedback. A live model sees exactly this same view.
    if len(history)>10:
        history = history[:2] + history[-8:]
    images_left = 4
    for m in reversed(history):
        keep = []
        for part in reversed(m['content']):
            if part['type'] in ('image','image_url'):
                if images_left == 0:
                    continue
                images_left -= 1
            keep.append(part)
        m['content'] = keep[::-1]
    return [{'role':'system','content':[{'type':'text','text':preface}]}] + [m for m in history if m['content']]


def load_images(messages, image_root=None):
    for message in messages:
        content = []
        for part in message['content']:
            if part['type'] == 'text':
                content.append(part)
                continue
            if part['type'] == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/'):
                    raise ValueError('Expected inline public camera image')
                source = io.BytesIO(base64.b64decode(url.split(',',1)[1], validate=True))
            elif image_root is not None and part['type'] == 'image':
                source = image_root / part['image']
                if not source.resolve().is_relative_to((image_root/'images').resolve()):
                    raise ValueError('Unexpected training image path')
            else:
                raise ValueError('Invalid image')
            with Image.open(source) as im:
                content.append({'type':'image','image':im.convert('RGB').resize((448,448))})
        message['content'] = content
    return messages
