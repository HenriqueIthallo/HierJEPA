"""Link one already allocated GPU via the authenticated google-colab-cli 0.8.1."""
import hashlib, json, sys

def recovered(row,item,run):
    """Only trust an old exec marker for this job with an idle kernel and matched export."""
    from pathlib import Path
    import os,json,tempfile,requests
    from colab_cli.contents import ContentsClient
    folder=Path(os.environ.get('HJ5_DATA','.'))/'runs'/run
    if not run or Path(run).name!=run or row.running!=f'exec({folder}/run.py)':return False
    proxy=item.runtime_proxy_info
    if not proxy.token or not proxy.url.startswith('https://'):return False
    try:
        meta=json.loads((folder/'result.json').read_bytes())
        if meta.get('step',0)<=0 or not meta.get('sha'):return False
        if not (folder/'modelo.hj5').is_file():return False
        with (folder/'modelo.hj5').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha']:return False
        session=row.model_copy(update=dict(url=proxy.url,token=proxy.token))
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'result.json'
            ContentsClient(session).download(f'/content/{run}/result.json',str(dest))
            if json.loads(dest.read_bytes())!=meta:return False
        response=requests.get(proxy.url.rstrip('/')+'/api/kernels',params={'authuser':'0','colab-runtime-proxy-token':proxy.token},timeout=12,allow_redirects=False)
        if response.status_code!=200:return False
        kernels=response.json()
        return bool(kernels) and all(k.get('execution_state')=='idle' for k in kernels)
    except Exception:return False

def resolve(state, alias, gpu, expected='',run=''):
    from colab_cli.state import SessionState
    assignments=state.client.list_assignments()
    matches=[a for a in assignments if a.variant.name=='GPU' and a.accelerator.value==gpu]
    if not matches:return 2,None
    if len(matches)!=1:return 3,None
    item=matches[0]
    fingerprint=hashlib.sha256(item.endpoint.encode()).hexdigest()
    known=state.store.list()
    local=[s for s in known.values() if s.endpoint==item.endpoint]
    if any(s.running for s in local):
        if len(local)!=1 or not expected or not recovered(local[0],item,run):return 6,None
    if expected and fingerprint!=expected:return 5,None
    if local:
        chosen=next((s for s in local if s.name==alias),local[0])
        alias=chosen.name
    else:
        if alias in known:return 4,None
        proxy=item.runtime_proxy_info
        if not proxy.token or not proxy.url.startswith('https://'):return 4,None
        state.store.add(SessionState(name=alias,endpoint=item.endpoint,accelerator=gpu,
            variant=item.variant.name,machine_shape=item.machine_shape.name,
            url=proxy.url,token=proxy.token,token_expires_at=proxy.expires_at()))
    return 0,dict(session=alias,fingerprint=fingerprint)

if __name__=='__main__':
    from colab_cli.common import state
    if sys.argv[1]=='--owned':
        name=sys.argv[2]
        row=state.store.get(name)
        if not row:sys.exit(4)
        matches=[x for x in state.client.list_assignments() if x.endpoint==row.endpoint]
        if not matches:code,result=2,None
        elif row.running:code,result=6,None
        elif len(matches)!=1 or matches[0].accelerator.value!='T4':code,result=4,None
        else:code,result=0,dict(session=name)
    else:
        code,result=resolve(state,*sys.argv[1:])
    if code in (2,5):print('HJ_PREVIOUS_GONE')
    if result:print('HJ_SESSION '+json.dumps(result))
    sys.exit(code)
