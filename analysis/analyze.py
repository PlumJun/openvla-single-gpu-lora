"""Usage: python analyze.py /path/to/openvla_analysis.zip [output_dir]. Requires pandas, numpy, matplotlib."""
import sys, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

z = zipfile.ZipFile(sys.argv[1]); out = Path(sys.argv[2] if len(sys.argv)>2 else 'analysis_output'); out.mkdir(parents=True,exist_ok=True)
D={n.split('--')[1]:pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith('training_metrics.csv')}
G=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('gradient_norm.csv'))))
short={'3000':'spatial_lora_r16_3000steps','7000':'spatial_lora_r16_10000steps','No clip':'spatial_lora_r16_warmstart7000_to10000','Clip 1.0':'spatial_lora_r16_gradclip7000_to10000'}
labels=['Base','LoRA 7k','LoRA 10k\nNo clip','LoRA 10k\nClip 1.0','Official\nSpatial']
keys=['raw_base','lora7000','noclip10000','gradclip10000','official']
rows=[]; actions=[]
for model,key in zip(labels,keys):
    name=next(n for n in z.namelist() if n.endswith(f'--{key}_spatial_3tasks_3trials_seed7.txt'))
    s=z.read(name).decode(); task=-1; ep=0; trial=0; current=[]; video=''
    for line in s.splitlines():
        if line.startswith('Task: '):
            desc=line[6:]
            if task==-1 or desc!=prev:
                task+=1
            prev=desc
        elif line.startswith('Starting episode '):
            ep+=1; trial=int(re.search(r'episode (\d+)',line)[1]); current=[]
        elif line.startswith('[ACTION_DEBUG]'):
            m=re.search(r'step=(\d+) model=\[([^]]+)\] executed=\[([^]]+)\] eef_delta=\[([^]]+)\] move_norm=([\d.eE+-]+)',line)
            assert m,line
            step=int(m[1]); a=np.fromstring(m[2],sep=' '); e=np.fromstring(m[3],sep=' '); delta=np.fromstring(m[4],sep=' '); move=float(m[5]); assert len(a)==len(e)==7
            current.append({'model':key,'task':task,'trial':trial,'episode':ep,'step':step,**{f'action_{i}':v for i,v in enumerate(a)},**{f'executed_{i}':v for i,v in enumerate(e)},'move_norm':move,'translation_norm':np.linalg.norm(a[:3]),'near_zero_translation':np.linalg.norm(a[:3])<0.01,'low_eef_motion':move<0.0001})
        elif line.startswith('Saved rollout MP4 at path '): video=line.split('path ',1)[1]
        elif line.startswith('Success: '):
            assert [r['step'] for r in current]==list(range(len(current)))
            success=line.split(': ')[1]=='True'; actions+=current
            rows.append({'model':key,'task':task,'trial':trial,'episode':ep,'success':success,'steps':len(current),'near_zero_translation_ratio':np.mean([r['near_zero_translation'] for r in current]),'low_eef_motion_ratio':np.mean([r['low_eef_motion'] for r in current]),'video':video})
    assert ep==9 and not re.search(r'Caught exception:',s),name
E=pd.DataFrame(rows); A=pd.DataFrame(actions); assert len(E)==45
E.to_csv(out/'episode_results.csv',index=False); A.to_csv(out/'action_steps.csv',index=False)
S=E.groupby('model').agg(episodes=('success','size'),successes=('success','sum'),success_rate=('success','mean'),mean_episode_steps=('steps','mean'),mean_episode_near_zero_ratio=('near_zero_translation_ratio','mean'),mean_episode_low_motion_ratio=('low_eef_motion_ratio','mean')).reindex(keys); S.to_csv(out/'evaluation_summary.csv'); print(S.to_string())
T=pd.concat([D[short[k]].assign(run=k) for k in ['No clip','Clip 1.0']]); T['block_end']=((T.step-1)//500+1)*500
M=['train_loss','action_accuracy','action_l1_loss']; T.groupby(['run','block_end'])[M].mean().to_csv(out/'warmstart_500step_means.csv'); T.groupby('run')[M].mean().to_csv(out/'warmstart_means.csv')
G.describe(percentiles=[.95,.99]).to_csv(out/'gradient_summary.csv')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.bbox':'tight','axes.titleweight':'bold'})
colors=['#64748b','#2563eb','#d97706','#15803d','#7c3aed']
def save(fig,name):
    fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=220); fig.savefig(out/(name+'.svg')); plt.close(fig)
for i,(m,title,ylabel) in enumerate(zip(M,['Training loss','Action token accuracy','Action L1 error'],['Cross-entropy loss','Accuracy (%)','Decoded token L1 (normalized space)'])):
    fig,ax=plt.subplots(figsize=(8.6,4.5)); scale=100 if m=='action_accuracy' else 1
    for k,c in [('No clip',colors[2]),('Clip 1.0',colors[3])]:
        d=D[short[k]]; ax.plot(d.step,d[m]*scale,color=c,alpha=.12,lw=.6); ax.plot(d.step,d[m].rolling(100,min_periods=100).mean()*scale,label=k+' (100-step mean)',color=c,lw=2)
    ax.axvline(8000,color='gray',ls='--',lw=1,label='Step 8000'); ax.set(xlabel='Optimizer step',ylabel=ylabel,title=title+' | Warm-start comparison'); ax.grid(alpha=.18); ax.legend(frameon=False); save(fig,f'0{i+1}_warmstart_{m}')
fig,ax=plt.subplots(figsize=(8.6,4.5)); ax.plot(G.step,G.grad_norm,color=colors[1],alpha=.35,lw=.7,label='Pre-clip norm'); ax.plot(G.step,G.grad_norm.rolling(100,min_periods=100).mean(),color=colors[1],lw=1.8,label='100-step mean'); ax.axhline(1,color=colors[2],ls='--',label='Clip threshold = 1.0'); ax.set(xlabel='Optimizer step',ylabel='Global gradient L2 norm',title='Gradient norm before clipping'); ax.legend(frameon=False); ax.grid(alpha=.18); save(fig,'04_gradient_norm')
fig,ax=plt.subplots(figsize=(8.6,4.5)); d=D[short['Clip 1.0']];
for m,l,c in zip(['gpu_allocated_gib','gpu_peak_allocated_gib','gpu_peak_reserved_gib'],['Allocated','Peak allocated','Peak reserved'],colors[:3]): ax.plot(d.step,d[m],label=l,color=c,lw=1.4)
ax.set(xlabel='Optimizer step',ylabel='GPU memory (GiB)',title='GPU memory | Clipped warm start',ylim=(0,42)); ax.legend(frameon=False); ax.grid(alpha=.18); save(fig,'05_gpu_memory')
fig,ax=plt.subplots(figsize=(8.6,4.5)); vals=S.success_rate*100; bars=ax.bar(labels,vals,color=colors); ax.bar_label(bars,labels=[f'{s}/9 ({s/9:.1%})' for s in S.successes],padding=4); ax.set(ylim=(0,110),ylabel='Success rate (%)',title='LIBERO-Spatial | 3 tasks × 3 trials per model'); ax.grid(axis='y',alpha=.18); save(fig,'06_success_rate')
fig,ax=plt.subplots(figsize=(8.6,4.5)); x=np.arange(5); ax.bar(x-.18,S.mean_episode_near_zero_ratio*100,.36,label='Translation command norm < 0.01',color=colors[1]); ax.bar(x+.18,S.mean_episode_low_motion_ratio*100,.36,label='EEF displacement < 0.0001 m',color=colors[2]); ax.set(xticks=x,xticklabels=labels,ylim=(0,105),ylabel='Mean per-episode share (%)',title='Low-motion behavior | Descriptive thresholds'); ax.legend(frameon=False,fontsize=9); ax.grid(axis='y',alpha=.18); save(fig,'07_low_motion')
fig,ax=plt.subplots(figsize=(8.6,4.5));
for k,c in [('No clip',colors[2]),('Clip 1.0',colors[3])]:
    pre=D[short['7000']].query('step <= 7000'); d=pd.concat([pre,D[short[k]]]); ax.plot(d.step,d.train_loss.rolling(100,min_periods=100).mean(),color=c,label=k,lw=1.7)
ax.axvline(7000,color='gray',ls='--',label='Shared adapter / warm start'); ax.set(xlabel='Optimizer step',ylabel='Cross-entropy loss',title='Training history | Shared 7k checkpoint'); ax.legend(frameon=False); ax.grid(alpha=.18); save(fig,'08_full_training_loss')
