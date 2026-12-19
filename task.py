from pathlib import Path
import json,sys,shutil,subprocess,hashlib
def args(cfg,folder):
    result=['--size',cfg['size'],'--contexts',str(cfg['ctx']),'--steps',str(cfg['steps']),'--save',str(cfg['save']),'--loops',str(cfg['loops']),'--out',str(folder),'--data',str(folder/'cache')]
    if cfg.get('pt550'):result.extend(['--epochs',str(cfg.get('epochs',1))])
    if (folder/'estado.pt').exists():result.append('--resume')
    for key,opt in [('memory','--no-memory'),('predict','--no-jepa'),('reg','--no-reg')]:
        if not cfg[key]:result.append(opt)
    return result
if __name__=='__main__':
    import torch,fcntl
    lock=open('task.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads(Path('config.json').read_text())
    assert torch.cuda.is_available() and cfg['gpu'] in torch.cuda.get_device_name(0)
    root=Path.cwd()
    folder=root
    if cfg['drive']:
        drive=Path('/content/drive/MyDrive')
        assert drive.is_dir()
        folder=drive/'HierJEPA5'/root.name
        folder.mkdir(parents=True,exist_ok=True)
    src='dataset'
    if cfg.get('pt550'):
        assert cfg['drive']
        src=drive/'HierJEPA-PT550.zip'
        if not src.is_file():raise FileNotFoundError('Coloque HierJEPA-PT550.zip na raiz de Meu Drive')
    if not (folder/'cache/index.json').exists():
        if (folder/'cache').exists():shutil.rmtree(folder/'cache')
        subprocess.run([sys.executable,'prepare.py',str(src),str(folder/'cache')],check=True)
    if cfg.get('minstep'):
        ck=torch.load(folder/'estado.pt',map_location='cpu',weights_only=True)
        assert ck['step']>=cfg['minstep'],'O checkpoint remoto está desatualizado'
        del ck
    opts=args(cfg,folder)
    if cfg.get('pt550'):
        local=root/'cache'
        shutil.copytree(folder/'cache',local,dirs_exist_ok=True)
        opts[opts.index('--data')+1]=str(local)
    subprocess.run([sys.executable,'-u','train.py',*opts],check=True)
    if folder!=root:shutil.copyfile(folder/'modelo.hj5','modelo.hj5')
    ck=torch.load(folder/'estado.pt',map_location='cpu',weights_only=True)
    Path('result.json').write_text(json.dumps(dict(step=ck['step'],goal=ck.get('goal'),sha=hashlib.sha256(Path('modelo.hj5').read_bytes()).hexdigest())))
