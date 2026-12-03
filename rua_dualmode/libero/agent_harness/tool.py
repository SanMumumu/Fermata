"""Restricted Python tool cells for CaPtain's public localhost episode API."""
import ast
import json
import math
import urllib.request

from jsonschema import validate


class RobotSession:
    """Accept literal tool arguments and references to previous public receipts."""
    def __init__(self, manifest, invoke):
        self.specs = {s['name']:s for s in manifest['capabilities']}
        self.specs['finish'] = {'argument_order':['note'], 'arguments_schema':{
            'type':'object', 'properties':{'note':{'type':'string'}}, 'additionalProperties':False}}
        self.invoke = invoke
        self.variables = {}

    def _value(self, node):
        if isinstance(node, ast.Name) and node.id in self.variables:
            return self.variables[node.id]
        if isinstance(node, ast.Subscript):
            container, key = self._value(node.value), self._value(node.slice)
            if not isinstance(container, (dict,list)) or type(key) not in (str,int):
                raise ValueError('Only public dict/list lookup is supported')
            return container[key]
        if isinstance(node, ast.List):
            return [self._value(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            return {self._value(k):self._value(v) for k,v in zip(node.keys,node.values)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value=self._value(node.operand)
            if type(value) in (float,int):
                return -value
        if isinstance(node, ast.Constant) and type(node.value) in (str,float,int,bool,type(None)):
            if isinstance(node.value,float) and not math.isfinite(node.value):
                raise ValueError('Nonfinite argument')
            return node.value
        raise ValueError('Expected a literal or a named public result')

    def run(self, code):
        if len(code)>4096:
            raise ValueError('Tool cell too long')
        body=ast.parse(code,mode='exec').body
        if len(body)!=1:
            raise ValueError('Use one robot call per decision')
        stmt=body[0]
        target=None
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            target=stmt.targets[0].id
        elif not isinstance(stmt,ast.Expr):
            raise ValueError('Expected an optional assignment to a robot call')
        call=stmt.value
        if not isinstance(call,ast.Call):
            raise ValueError('Expected a robot call')
        fn=call.func
        if isinstance(fn,ast.Attribute) and isinstance(fn.value,ast.Name) and fn.value.id=='robot':
            name=fn.attr
        elif isinstance(fn,ast.Name):
            name=fn.id
        else:
            raise ValueError('Unknown robot function')
        if name not in self.specs:
            raise ValueError('Unknown robot function')
        spec=self.specs[name]
        if len(call.args)>len(spec['argument_order']):
            raise ValueError('Too many positional arguments')
        args={k:self._value(v) for k,v in zip(spec['argument_order'],call.args)}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in args:
                raise ValueError('Duplicate or expanded keyword arguments')
            args[kw.arg]=self._value(kw.value)
        validate(args,spec['arguments_schema'])
        response=self.invoke(name,args)
        if target:
            self.variables[target]=response
        return name,args,response


class CaptainClient:
    """Only trusted code chooses a localhost port and the three public endpoints."""
    def __init__(self, port):
        if type(port)!=int or not 0<port<65536:
            raise ValueError('Invalid simulator port')
        self.base=f'http://127.0.0.1:{port}'
        self.http=urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, route, payload=None):
        req=urllib.request.Request(self.base+route,
            data=None if payload is None else json.dumps(payload,allow_nan=False).encode(),
            headers={'Content-Type':'application/json'})
        with self.http.open(req,timeout=120) as resp:
            return json.load(resp)

    def session(self):
        return RobotSession(self.request('/manifest')['manifest'],self.invoke)

    def invoke(self,name,args):
        if name=='finish':
            return self.request('/finish',{'source':'agent','note':args.get('note','')})
        return self.request('/call',{'name':name,'arguments':args})
