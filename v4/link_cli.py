"""Optional adapter for a single GPU returned by the authenticated Colab CLI."""
def bind(state, name, gpu):
    from colab_cli.state import SessionState
    known=state.store.list()
    if name in known:return 4
    occupied={s.endpoint for s in known.values()}
    matches=[a for a in state.client.list_assignments()
             if a.variant.name=='GPU' and a.accelerator.value==gpu and a.endpoint not in occupied]
    if not matches:return 2
    if len(matches)!=1:return 3
    a=matches[0]
    proxy=a.runtime_proxy_info
    if not proxy.token or not proxy.url.startswith('https://'):return 4
    state.store.add(SessionState(name=name,endpoint=a.endpoint,accelerator=gpu,
        variant=a.variant.name,machine_shape=a.machine_shape.name,
        url=proxy.url,token=proxy.token,token_expires_at=proxy.expires_at()))
    return 0

if __name__=='__main__':
    import sys
    from colab_cli.common import state
    op,name,gpu=sys.argv[1:]
    if op=='bind':
        sys.exit(bind(state,name,gpu))
    if op=='detach':
        state.store.remove(name)
    else:sys.exit(4)
