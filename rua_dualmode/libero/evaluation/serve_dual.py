"""Expose ACT and CaPtain chat on two loopback ports backed by the very same VLM."""

import argparse
import ast
import base64
import io
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import re
import threading
import time
import uuid

from PIL import Image
from rua_dualmode.libero.agent_harness import program_wire as program_wire
from rua_dualmode.libero.agent_harness.contract import compact_system, xml_target, xml_action


def public_chat(messages,tools,compact=False,program_encoding=None):
    chat=[]
    for m in messages:
        role=m['role']
        content=m.get('content') or ''
        if role=='assistant':
            copy={**m,'tool_calls':[]}
            for tool in m.get('tool_calls',[]):
                fn=tool['function']
                args=fn['arguments']
                if isinstance(args,str):args=json.loads(args)
                if 'input' not in args:args={'input':args.get('code',args.get('source',''))}
                copy['tool_calls'].append({'function':{'name':fn['name'],'arguments':args}})
            if program_encoding and copy['tool_calls']:
                content=program_wire.serialize(program_wire.program_from_message(copy),program_encoding)
            else:
                if compact:
                    content=xml_target(copy)
                else:
                    from rua_dualmode.training.causal_samples import target_text
                    content=target_text(copy)
        parts=[]
        if role=='tool':
            role='user'
            parts.append({'type':'text','text':'Python execution result:\n'})
        if isinstance(content,str):parts.append({'type':'text','text':content})
        else:
            for part in content:
                if part['type']=='text':parts.append(part)
                elif part['type']=='image_url':
                    url=part['image_url']['url']
                    if not url.startswith('data:image/'):raise ValueError('Expected an attached public image')
                    with Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1],validate=True))) as im:
                        parts.append({'type':'image','image':im.convert('RGB').resize((224,224))})
                else:raise ValueError('Unknown public message part')
        chat.append({'role':role,'content':parts})
    declared=[t for t in tools if t.get('type')=='function' and t.get('function',{}).get('name')=='python']
    if len(declared)!=1 or len(tools)!=1:
        raise ValueError('The live CaPtain contract must expose exactly one Python tool')
    if compact:
        if chat[0]['role']!='system':raise ValueError('Expected a system instruction')
        chat[0]['content']=[{'type':'text','text':compact_system(chat[0]['content'],program_encoding)}]
        return chat
    interface=('You control this simulated robot using this public function schema:\n'+
               json.dumps(declared[0]['function'],ensure_ascii=False)+
               '\nReturn the next Python cell inside one ```python code fence. The harness executes it and returns its result.')
    if chat and chat[0]['role']=='system':
        chat[0]['content'].append({'type':'text','text':interface})
    else:
        chat.insert(0,{'role':'system','content':[{'type':'text','text':interface}]})
    return chat


def decode_answer(output):
    message={'role':'assistant','content':''}
    text=output
    reason=re.match(r'\s*<think>(.*?)</think>\s*',text,re.S)
    if reason:
        message['reasoning_content']=reason.group(1).strip()
        text=text[reason.end():]
    xml=xml_action(text)
    if xml:
        message['content']=xml[0]
        message['tool_calls']=[{'id':'call_'+uuid.uuid4().hex,'type':'function','function':{
            'name':'python','arguments':json.dumps({'input':xml[1]})}}]
        return message
    code=re.search(r'```python[ \t]*\n(.*?)```',text,re.S)
    if code:
        message['content']=text[:code.start()].strip()
        message['tool_calls']=[{'id':'call_'+uuid.uuid4().hex,'type':'function','function':{
            'name':'python','arguments':json.dumps({'input':code.group(1).strip()})}}]
    else:message['content']=text.strip()
    return message


def required_answer(text):
    """Separate a missing transport delimiter from the model's unmodified program."""
    message=decode_answer(text)
    if message.get('tool_calls'):
        return message,None
    prefix='<tool_call>{"name":"python","arguments":{"input":"'
    end='}}</tool_call>'
    if text.startswith(prefix) and text.endswith(end):
        encoded=text[len(prefix):-len(end)]
        try:
            source=json.loads('"'+encoded+'"')
            ast.parse(source,mode='exec')
        except (ValueError,SyntaxError):
            return message,None
        wrapped='<tool_call>'+json.dumps({'name':'python','arguments':{'input':source}})+'</tool_call>'
        return decode_answer(wrapped),'missing_outer_string_delimiter'
    return message,None


def generate_completion(policy, chat, prefix, limit, sampling, stop):
    """Generate on the attached VLM under the same lock used to disable LoRA for ACT."""
    import torch
    vision = policy.vlm.processor
    device = policy.vlm.model.device
    with policy.mode_lock, torch.inference_mode():
        batch = vision.apply_chat_template(chat, tokenize=True, return_tensors="pt", return_dict=True,
                                           add_generation_prompt=True).to(device)
        if prefix:
            extra = vision.tokenizer.encode(prefix, add_special_tokens=False, return_tensors="pt").to(device)
            batch["input_ids"] = torch.cat([batch.input_ids, extra], dim=1)
            batch["attention_mask"] = torch.cat([batch.attention_mask, torch.ones_like(extra)], dim=1)
        n = batch.input_ids.shape[-1]
        result = policy.vlm.model.generate(**batch, max_new_tokens=limit, **sampling, **stop)
        tokens = result[0, n:]
        return prefix + vision.tokenizer.decode(tokens, skip_special_tokens=True), n, tokens.numel()


def run(args):
    import torch
    from vla_eval.model_servers.serve import serve
    from rua_dualmode.libero.evaluation.serve import ReleaseServer
    from rua_dualmode.server.dual_mode_policy import multimodal_messages
    torch.manual_seed(7)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'launch.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2))
    server=None
    if args.instruct_reference:
        from rua_dualmode.server.dual_mode_policy import program_backbone
        policy=program_backbone('Qwen')
    else:
        server=ReleaseServer(args.backbone,args.out,4)
        policy=server.policy
    if args.adapter:policy.attach_agent_adapter(path=args.adapter)
    policy.vlm.model.eval()
    if server is not None:policy.framework.eval()
    demonstration=json.loads(args.icl.read_text())['messages'] if args.icl else []
    for message in demonstration:
        if isinstance(message['content'],list):
            for part in message['content']:
                if part['type']=='image':
                    with Image.open(part['image']) as im:
                        part['image']=im.convert('RGB').resize((224,224))
    vision=policy.vlm.processor
    tr=args.out/'text_generations.jsonl'

    class Chat(BaseHTTPRequestHandler):
        def send_json(self,status,value):
            body=json.dumps(value).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)

        def do_GET(self):
            self.send_json(200,{'data':[{'id':args.model}]})

        def do_POST(self):
            if self.path!='/v1/chat/completions':return self.send_json(404,{'error':'unknown endpoint'})
            try:
                req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                with policy.mode_lock,torch.inference_mode():
                    start=time.monotonic()
                    if args.cell_view:
                        from rua_dualmode.libero.agent_harness.cell_view import public_cells, load_images
                        tools=req.get('tools',[])
                        if len(tools)!=1 or tools[0].get('function',{}).get('name')!='python':
                            raise ValueError('Expected the persistent Python tool')
                        chat=load_images(public_cells(req['messages'],measured=args.measured_receipts))
                    else:
                        chat=public_chat(req['messages'],req.get('tools',[]),args.compact,args.program_encoding)
                    if demonstration:chat[1:1]=multimodal_messages(demonstration)
                    prefix='<tool_call>{"name":"python","arguments":{"input":"' if args.require_tool else ''
                    if args.program_encoding:prefix=program_wire.opening(args.program_encoding)
                    limit=min(req.get('max_tokens',args.token_cap),args.token_cap)
                    stop={'stop_strings':['</tool_call>'],'tokenizer':vision.tokenizer} if args.compact else {}
                    if args.program_encoding:stop={'stop_strings':[program_wire.ending(args.program_encoding)],'tokenizer':vision.tokenizer}
                    temperature=float(req.get('temperature',1.0))
                    sampling={'do_sample':True,'temperature':temperature,'top_p':float(req.get('top_p',1.0)),'top_k':0} if args.request_sampling and temperature>0 else {'do_sample':False}
                    raw,n,token_count=generate_completion(policy,chat,prefix,limit,sampling,stop)
                    if args.program_encoding:
                        msg={'role':'assistant','content':''}
                        repair=None
                        try:
                            code=program_wire.deserialize(raw.rstrip() if args.cell_view else raw,args.program_encoding)
                            msg['tool_calls']=[{'id':'call_'+uuid.uuid4().hex,'type':'function','function':{
                                'name':'python','arguments':json.dumps({'input':code})}}]
                        except (TypeError,ValueError):
                            pass
                    else:
                        msg,repair=required_answer(raw) if args.require_tool else (decode_answer(raw),None)
                    rejected=bool(args.feedback_on_invalid and args.require_tool and not msg.get('tool_calls'))
                    if rejected:
                        # The prefixed '<tool_call>' is invalid Python. The actual sandbox returns its SyntaxError,
                        # which the model sees on the next turn without any robot dispatch or synthesized action.
                        msg={'role':'assistant','content':'','tool_calls':[{'id':'call_'+uuid.uuid4().hex,'type':'function',
                             'function':{'name':'python','arguments':json.dumps({'input':raw})}}]}
                    with tr.open('a') as f:
                        f.write(json.dumps(dict(start_wall=time.time(),wall_s=time.monotonic()-start,prompt_tokens=n,
                                completion_tokens=token_count,called=bool(msg.get('tool_calls')) and not rejected,format_error_feedback=rejected,sampling=sampling,transport_repair=repair,output=raw))+'\n')
                self.send_json(200,{'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion','model':args.model,
                      'choices':[{'index':0,'message':msg,'finish_reason':'tool_calls' if msg.get('tool_calls') else 'stop'}],
                      'usage':{'prompt_tokens':n,'completion_tokens':token_count,'total_tokens':n+token_count}})
            except Exception as err:
                self.log_error('%r',err)
                self.send_json(400,{'error':{'message':str(err)[:400]}})

    http=ThreadingHTTPServer(('127.0.0.1',args.chat_port),Chat)
    if server is None:
        http.serve_forever()
        return
    threading.Thread(target=http.serve_forever,daemon=True).start()
    try:serve(server,'127.0.0.1',args.act_port)
    finally:http.shutdown();http.server_close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('act_port',type=int);p.add_argument('chat_port',type=int);p.add_argument('out',type=Path)
    p.add_argument('--backbone',choices=('PI','OFT'),default='PI')
    p.add_argument('--adapter',type=Path);p.add_argument('--token-cap',type=int,default=1024)
    p.add_argument('--compact',action='store_true')
    p.add_argument('--instruct-reference',action='store_true')
    p.add_argument('--icl',type=Path);p.add_argument('--require-tool',action='store_true')
    p.add_argument('--request-sampling',action='store_true');p.add_argument('--feedback-on-invalid',action='store_true')
    p.add_argument('--cell-view',action='store_true')
    p.add_argument('--measured-receipts',action='store_true')
    p.add_argument('--program-encoding',choices=('raw','xml'))
    options=p.parse_args()
    if options.measured_receipts and not options.cell_view:
        p.error('--measured-receipts requires --cell-view')
    if options.cell_view and options.program_encoding!='raw':
        p.error('--cell-view uses raw Python programs')
    if options.program_encoding and not (options.require_tool and options.compact and options.feedback_on_invalid):
        p.error('--program-encoding uses the compact, required Python tool with invalid-program feedback')
    run(options)
