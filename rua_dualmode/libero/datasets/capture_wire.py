"""Persist only the public prompt actually sent and its exact, content-addressed images."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def install(directory):
    from captain_harness.react.chat_llm import ChatCompletionsClient
    dest=Path(directory)
    images=dest/'public_chat/images'
    images.mkdir(parents=True,exist_ok=False)
    original=ChatCompletionsClient.build_request
    count=0
    def capture(client,body):
        nonlocal count
        request,custom,stats=original(client,body)
        count+=1
        visible=deepcopy(request['messages'])
        for msg in visible:
            content=msg.get('content')
            if not isinstance(content,list):continue
            for part in content:
                if part.get('type')!='image_url':continue
                src=part['image_url']['url']
                header,b64=src.split(',',1)
                if header not in ('data:image/png;base64','data:image/jpeg;base64','data:image/webp;base64'):
                    raise ValueError('Unexpected model-visible image encoding')
                raw=base64.b64decode(b64,validate=True)
                name=hashlib.sha256(raw).hexdigest()+'.'+header.split('/')[1].split(';')[0]
                image=images/name
                if not image.exists():image.write_bytes(raw)
                part.clear();part.update(type='image',image='images/'+name)
        path=dest/'public_chat'/f'request-{count:04d}.json'
        path.write_text(json.dumps({'messages':visible,'tools':request.get('tools',[]),'request':count},
                                   ensure_ascii=False)+'\n')
        return request,custom,stats
    ChatCompletionsClient.build_request=capture
