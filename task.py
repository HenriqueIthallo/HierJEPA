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
    import threading,fcntl
    def pulse():
        while not stopped.wait(15): print('HJ_PULSE',flush=True)
    def stage(phase):print('HJ_STAGE '+json.dumps(dict(phase=phase)),flush=True)
    stopped=threading.Event()
    threading.Thread(target=pulse,daemon=True).start()
    stage('Verificando ambiente no Colab')
    import torch
    lock=open('task.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads(Path('config.json').read_text())
    if not torch.cuda.is_available() or cfg['gpu'] not in torch.cuda.get_device_name(0):
        raise RuntimeError('HJ_GPU_MISMATCH')
    stage('GPU confirmada no Colab · '+torch.cuda.get_device_name(0))
    root=Path.cwd()
    folder=root
    if cfg['drive']:
        stage('Verificando Google Drive')
        drive=Path('/content/drive/MyDrive')
        if not drive.is_dir():raise RuntimeError('HJ_DRIVE_LOST')
        folder=drive/'HierJEPA5'/root.name
        folder.mkdir(parents=True,exist_ok=True)
    if cfg.get('minstep'):
        stage('Verificando checkpoint salvo')
        if not (folder/'estado.pt').is_file():raise RuntimeError('HJ_CK_MISSING')
        ck=torch.load(folder/'estado.pt',map_location='cpu',weights_only=True)
        if ck['step']<cfg['minstep']:raise RuntimeError('HJ_CK_STALE')
        stage('Checkpoint encontrado no Drive · passo '+str(ck['step']))
        del ck
    src='dataset'
    if cfg.get('pt550'):
        assert cfg['drive']
    if not (folder/'cache/index.json').exists():
        if cfg.get('pt550'):
            stage('Localizando PT550 no Drive')
            src=drive/'HierJEPA-PT550.zip'
            if not src.is_file():raise FileNotFoundError('Coloque HierJEPA-PT550.zip na raiz de Meu Drive')
        if (folder/'cache').exists():shutil.rmtree(folder/'cache')
        if cfg.get('pt550'):
            stage('Copiando ZIP para o Colab')
            local_zip=root/src.name
            shutil.copyfile(src,local_zip)
            src=local_zip
        subprocess.run([sys.executable,'-u','prepare.py',str(src),str(folder/'cache')],check=True)
    else:stage('Reutilizando dados preparados')
    opts=args(cfg,folder)
    if cfg.get('minstep') and '--resume' not in opts:raise RuntimeError('HJ_CK_MISSING')
    if cfg.get('pt550'):
        stage('Copiando cache para o disco do Colab')
        local=root/'cache'
        shutil.copytree(folder/'cache',local,dirs_exist_ok=True)
        opts[opts.index('--data')+1]=str(local)
    stage('Iniciando o treinador')
    subprocess.run([sys.executable,'-u','train.py',*opts],check=True)
    stage('Conferindo o modelo exportado')
    if folder!=root:shutil.copyfile(folder/'modelo.hj5','modelo.hj5')
    ck=torch.load(folder/'estado.pt',map_location='cpu',weights_only=True)
    Path('result.json').write_text(json.dumps(dict(step=ck['step'],goal=ck.get('goal'),sha=hashlib.sha256(Path('modelo.hj5').read_bytes()).hexdigest())))
