import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys; sys.argv += ['/home/claude/proje/makale/figures'] if len(sys.argv)<2 else []
OUT=sys.argv[1]
import os
TRL=os.environ.get('FIG_LANG','en')=='tr'
def T(en,tr): return tr if TRL else en
INK,INK2,GRID='#191919','#666666','#e6e6e6'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight','axes.edgecolor':INK2,'xtick.color':INK2,'ytick.color':INK2})
L=['Marine Debris','Dense Sargassum','Sparse Floating Algae','Natural Organic Material','Ship','Oil Spill','Marine Water','Sediment-Laden Water','Foam','Turbid Water','Shallow Water','Waves & Wakes','Oil Platform','Jellyfish','Sea snot']
if TRL: L=['Deniz çöpü','Yoğun Sargassum','Seyrek yüzen alg','Doğal organik madde','Gemi','Petrol sızıntısı','Deniz suyu','Sediment yüklü su','Köpük','Bulanık su','Sığ su','Dalga ve iz','Petrol platformu','Denizanası','Müsilaj']
d=np.array([0.00336,0.00241,0.00336,0.00142,0.00775,0.18452,0.34775,0.20638,0.00062,0.1169,0.09188,0.01309,0.00917,0.00176,0.00963])*100
o=np.argsort(-d); fig,ax=plt.subplots(figsize=(5.6,3.8))
ax.barh(range(15),d[o],0.7,color='#257de0'); ax.set_xscale('log'); ax.set_yticks(range(15)); ax.set_yticklabels([L[i] for i in o]); ax.invert_yaxis()
for i,v in enumerate(d[o]): ax.text(v*1.08,i,'%.2f'%v if v<1 else '%.1f'%v,va='center',fontsize=7,color=INK)
ax.set_xlabel(T('Share of annotated pixels (%, log scale)','Etiketli piksellerin payı (%, log ölçek)')); ax.grid(axis='x',color=GRID,lw=.6); ax.set_axisbelow(True)
for e in ('pdf','png'): fig.savefig(f'{OUT}/fig_class_distribution.{e}')
plt.close(fig)
# band resolution
B=['B1','B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']; R=[60,10,10,10,20,20,20,10,20,20,20]
C={10:'#257de0',20:'#f47230',60:'#6a4ce2'}
fig,ax=plt.subplots(figsize=(5.8,2.4))
for i,(b,r) in enumerate(zip(B,R)):
    ax.bar(i,240//(r//10),0.7,color=C[r]); ax.text(i,240//(r//10)+6,'×%d'%(r//10) if r>10 else '',ha='center',fontsize=8,color=INK)
ax.set_xticks(range(11)); ax.set_xticklabels(B); ax.set_ylabel(T('Native patch size (px)','Özgün yama boyutu (piksel)')); ax.set_ylim(0,270)
for r,c in C.items(): ax.bar(0,0,color=c,label='%d m'%r)
ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18)); ax.grid(axis='y',color=GRID,lw=.6); ax.set_axisbelow(True)
for e in ('pdf','png'): fig.savefig(f'{OUT}/fig_band_resolution.{e}')
plt.close(fig)
# pipeline
fig,ax=plt.subplots(figsize=(10.5,3.6)); ax.set_xlim(0,100); ax.set_ylim(0,36); ax.axis('off')
def box(x,y,w,h,t,ec,fc,fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',ec=ec,fc=fc,lw=1.4))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=INK,weight='bold' if bold else 'normal')
def arr(x1,x2,y): ax.annotate('',(x2,y),(x1,y),arrowprops=dict(arrowstyle='->',color=INK2,lw=1.3))
box(1,6,15,24,T('MADOS patch\n240×240 @10 m\n\n10 m: B2 B3 B4 B8\n20 m: B5–B7 B8A\n         B11 B12\n60 m: B1','MADOS yaması\n240×240 @10 m\n\n10 m: B2 B3 B4 B8\n20 m: B5–B7 B8A\n         B11 B12\n60 m: B1'),'#999','#f7f7f7')
box(21,4,24,28,'','#f47230','#fdeee6'); ax.text(33,27.5,T('(1) Resolution harmonisation\n(the only varied step)','(1) Çözünürlük eşitleme\n(değiştirilen tek adım)'),ha='center',va='center',fontsize=8,weight='bold',color=INK)
for i,(t,ec) in enumerate([(T('D0  Nearest neighbour (baseline)','D0  En yakın komşu (temel)'),'#257de0'),(T('D1  Bicubic (control)','D1  Bikübik (kontrol)'),'#f47230'),(T('D2  HPF detail injection (proposed)','D2  HPF ayrıntı aktarımı (önerilen)'),'#00b894')]):
    box(23,18-i*6.5,20,4.5,t,ec,'white',6.3 if TRL else 7)
box(50,6,18,24,T('(2) MariNeXt\nSegNeXt-Tiny encoder\n+ decoder\n\nfixed: split, VSCP,\n80 epochs, Adam,\nEMA, 8× TTA','(2) MariNeXt\nSegNeXt-Tiny kodlayıcı\n+ kod çözücü\n\nsabit: bölünme, VSCP,\n80 epok, Adam,\nEMA, 8× TTA'),'#999','#f0f0f0',7.5)
box(73,6,26,24,T('(3) Evaluation\nmIoU, macro-F1, per-class IoU\n5 seeds, scene bootstrap 95% CI,\nHolm correction\nWald RMSE / SAM, runtime\n\n(4) Gradio prototype','(3) Değerlendirme\nmIoU, makro-F1, sınıf bazlı IoU\n5 tohum, sahne bootstrap %95 GA,\nHolm düzeltmesi\nWald RMSE / SAM, süre\n\n(4) Gradio prototipi'),'#00b894','#e6f6f1',7.5)
arr(16.8,20.5,18); arr(45.8,49.5,18); arr(68.8,72.5,18)
for e in ('pdf','png'): fig.savefig(f'{OUT}/fig_pipeline.{e}')
print('ok')
