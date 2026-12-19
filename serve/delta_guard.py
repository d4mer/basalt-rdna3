from pathlib import Path
import hashlib,json
def capable(cfg):
    binary=Path(cfg.get('engine_bin') or '/nonexistent').resolve()
    root=Path(__file__).resolve().parents[1]
    args=cfg.get('args',[])
    return (binary==root/'basalt-json' and cfg.get('arch')=='qwen4exp' and '--batch-mtp' in args
            and '--slots' in args and args[args.index('--slots')+1]=='4'
            and cfg.get('tokenizer',{}).get('vocab.json')==(root/'vocab.json').read_bytes()
            and hashlib.sha256(binary.read_bytes()).hexdigest()=='450ae82b12f06c56baedc04623aa90ba55d4b810e6cf4589a4430a6f10d85de8')
def check(s,depth=0):
    if depth>16 or not isinstance(s,dict) or s.get('type') not in ('object','array','string','integer','number','boolean','null'):
        raise ValueError('unsupported JSON schema type or depth')
    if set(s)-{'type','description','title','enum','properties','items','additionalProperties','required'}:
        raise ValueError('unsupported JSON schema keyword')
    if 'enum' in s and (not isinstance(s['enum'],list) or not s['enum'] or s['type']!='string' or not all(isinstance(v,str) for v in s['enum'])):
        raise ValueError('only string enums supported')
    props=s.get('properties',{})
    req=s.get('required',[])
    if not isinstance(props,dict) or not isinstance(req,list) or not all(isinstance(k,str) and k in props for k in req) or not isinstance(s.get('additionalProperties',True),bool):
        raise ValueError('invalid object schema')
    for child in props.values():check(child,depth+1)
    if 'items' in s:check(s['items'],depth+1)
def guard(on,tools,raw,fmt):
    if raw and '"strict": true' in json.dumps(raw):raise ValueError('strict tools unavailable on Delta')
    if not fmt or fmt.get('type')=='text':return None
    if not on or tools or raw:raise ValueError('JSON constraints unavailable on this profile or with tools')
    if fmt['type']=='json_object':return {'kind':'json_object'}
    if fmt['type']!='json_schema':raise ValueError('unsupported response format')
    s=fmt['json_schema']['schema']
    if len(json.dumps(s))>16384:raise ValueError('schema too large')
    check(s)
    return {'kind':'json_schema','schema':s}
