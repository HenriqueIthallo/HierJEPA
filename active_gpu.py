"""Link one already allocated GPU via the authenticated google-colab-cli 0.8.1."""
import hashlib, json, sys

def resolve(state, alias, gpu, expected=''):
    from colab_cli.state import SessionState
    assignments=state.client.list_assignments()
    matches=[a for a in assignments if a.variant.name=='GPU' and a.accelerator.value==gpu]
    if not matches:return 2,None
    if len(matches)!=1:return 3,None
    item=matches[0]
    fingerprint=hashlib.sha256(item.endpoint.encode()).hexdigest()
    if expected and fingerprint!=expected:return 5,None
    known=state.store.list()
    local=[s for s in known.values() if s.endpoint==item.endpoint]
    if any(s.running for s in local):return 6,None
    if local:
        chosen=next((s for s in local if s.name==alias),local[0])
        alias=chosen.name
    else:
        if alias in known:return 5,None
        proxy=item.runtime_proxy_info
        if not proxy.token or not proxy.url.startswith('https://'):return 4,None
        state.store.add(SessionState(name=alias,endpoint=item.endpoint,accelerator=gpu,
            variant=item.variant.name,machine_shape=item.machine_shape.name,
            url=proxy.url,token=proxy.token,token_expires_at=proxy.expires_at()))
    return 0,dict(session=alias,fingerprint=fingerprint)

if __name__=='__main__':
    from colab_cli.common import state
    code,result=resolve(state,*sys.argv[1:])
    if result:print('HJ_SESSION '+json.dumps(result))
    sys.exit(code)
