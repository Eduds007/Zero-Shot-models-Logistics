import os,csv,json,hashlib,shutil,sqlite3,subprocess,glob,collections,tarfile,io
H=os.path.expanduser('~/'); R=H+'Desktop/Zero-Shot-models-Logistics/'; P=R+'dataset/pipeline/'; Q=H+'claude_review_ctrl/'
O=R+'reproducibility/'; T=H+'tese_dados_treino/'
assert not os.path.exists(O) and not os.path.exists(T)
for d in ('scripts/late_experiments','scripts/reproduction','results','review','incomplete','training_data','environment'): os.makedirs(O+d)
os.makedirs(T)
def put(src,dst):
    t=open(src,encoding='utf-8',errors='replace').read().replace('~/','~/').replace("supervisor's","supervisor's").replace('supervisor','supervisor')
    open(O+dst,'w').write(t)
for f in glob.glob(Q+'*.py')+glob.glob(Q+'DESIGN*.md')+glob.glob(Q+'judge/score.py'):
    b=os.path.basename(f); put(f,('incomplete/' if b.startswith('q7') else 'scripts/late_experiments/')+b)
for f in glob.glob(Q+'*.json')+[Q+'abcd.log']:
    b=os.path.basename(f); put(f,('incomplete/' if b.startswith('results7') else 'results/')+b)
put(Q+'zs_rerun/eval.json','results/zero_shot_eval.json'); put(Q+'judge/score.json','review/agent_vs_operator.json')
put(Q+'judge/key.json','review/operator_decisions.json'); put(Q+'judge/verdicts_locked.tsv','review/agent_decisions.tsv'); put(Q+'judge/adjudicate/manifest.json','review/second_review_manifest.json')
for f in glob.glob(H+'repro_check_20261215/*.py'): put(f,'scripts/reproduction/'+os.path.basename(f))
for f in ('recompute.log','rebuild_report_gpu2.json','retrain_g.json','reinfer.log'): put(H+'repro_check_20261215/'+f,'results/reproduction_'+f)
c=sqlite3.connect('file:'+P+'pipeline.db?mode=ro',uri=True); cur=c.execute('select captured_at,class_name,sam3_mean_confidence,sam3_status,review_status,reviewed_at,incorporated_in_batch from frames order by 1,2')
w=csv.writer(open(O+'review/frames.csv','w')); w.writerow([x[0] for x in cur.description]); w.writerows(cur)
open(O+'environment/requirements.lock','w').write(subprocess.run([R+'.venv/bin/python','-m','pip','freeze'],capture_output=True,text=True).stdout or subprocess.run(['uv','pip','freeze','-p',R+'.venv/bin/python'],capture_output=True,text=True).stdout)
B={b:P+'baseline_batches/'+b for b in sorted(os.listdir(P+'baseline_batches'))}; B['real_round_20261102']=P+'training_batches/pipeline_finetune_20261102_122735'
sha={}
def h(p):
    if p not in sha: sha[p]=hashlib.sha256(open(p,'rb').read()).hexdigest()
    return sha[p]
def group(t):
    if '/dataset/dataset/' in t: return 'loco_annotated'
    if '/loco_unannotated_full/' in t: return 'loco_unannotated'
    if '/incoming/' in t or '/approved_pending_training/' in t or '/capture_' in t or '/env_capture' in t: return 'robot_frames'
    if 'isaac' in t or 'synth_' in t: return 'isaac_renders'
    return 'generated' # copy-paste images
G=collections.defaultdict(dict)
for n,d in B.items():
    w=csv.writer(open(O+f'training_data/{n}.csv','w')); w.writerow(['split','file','group','sha256'])
    with tarfile.open(T+f'labels_{n}.tar.gz','w:gz') as tf:
        for s in ('train','val'):
            for f in sorted(os.listdir(f'{d}/images/{s}')):
                t=os.path.realpath(f'{d}/images/{s}/{f}'); g=group(t)
                if 'copy' in os.path.basename(t) or '_cp' in os.path.basename(t): g='generated'
                x=h(t); G[g][x]=t; w.writerow([s,f,g,x])
                l=f'{d}/labels/{s}/{os.path.splitext(f)[0]}.txt'
                if os.path.exists(l): tf.add(os.path.realpath(l),f'{n}/labels/{s}/{os.path.basename(l)}')
        for x in ('data.yaml','manifest.json'):
            if os.path.exists(f'{d}/{x}'): tf.add(f'{d}/{x}',f'{n}/{x}')
for g,m in G.items():
    with tarfile.open(T+f'images_{g}.tar','w') as tf:
        for x,t in sorted(m.items()): tf.add(t,f'images/{x}{os.path.splitext(t)[1]}')
    print(g,len(m),round(os.path.getsize(T+f'images_{g}.tar')/1e6),'MB',list(m.values())[:2])
w=csv.writer(open(O+'CHECKSUMS.csv','w')); w.writerow(['file','bytes','sha256'])
for f in sorted(os.listdir(T)): w.writerow([f,os.path.getsize(T+f),hashlib.file_digest(open(T+f,'rb'),'sha256').hexdigest()])
W=R+'runs/detect/'
for p in [W+'yolo_runs/loco_full_v3/weights/best.pt',W+'production/best.pt']+sorted(glob.glob(W+'yolo_runs/baseline_*_s[012]/weights/last.pt'))+sorted(glob.glob(W+'yolo_runs/pipeline_finetune_20261102_122735_s*/weights/last.pt')):
    w.writerow([p.replace(R,''),os.path.getsize(p),h(p)])
print('BUILD DONE')
