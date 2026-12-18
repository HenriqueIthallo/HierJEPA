import json
def emit(kind,msg,**data):
    print('HJ4 '+json.dumps(dict(kind=kind,msg=msg,**data),ensure_ascii=False,allow_nan=False),flush=True)
