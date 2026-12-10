import json,re,io
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import cairosvg
from PIL import Image
p=Path(__file__).resolve().parents[1]; out=Path(__file__).parent
fs=8.5
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':fs,'axes.labelsize':fs,'legend.fontsize':fs,'xtick.labelsize':fs,'ytick.labelsize':fs,'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777777','axes.linewidth':.65,'xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#dddddd','grid.linewidth':.6,'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42})
f,axs=plt.subplots(1,2,figsize=(7,2.57)); f.subplots_adjust(left=.105,right=.98,bottom=.20,top=.87,wspace=.30)
for ax,l in zip(axs,'ab'):
    f.text(ax.get_position().x0,.89,f'({l})',fontweight='bold',va='bottom',ha='left')
    ax.tick_params(length=3,width=.65)
blue='#2875ce'; orange='#ed6530'
d=[json.loads(l) for l in (p/'recalculated/radiation_stable.jsonl').open()]
for a,k in zip(axs,['radius','wavelength']):
 for pm,c,label in [(False,orange,'Closed PEC pipe'),(True,blue,'Radial PML')]:
  r=sorted([r for r in d if r['kind']==k and r['pml']==pm],key=lambda r:r['x']); a.plot([r0['x']*(1000 if k=='wavelength' else 1) for r0 in r],[100*r0['eta'] for r0 in r],color=c,lw=1.5,marker='o' if k=='radius' else None,ms=3,label=label)
 a.set(xlabel='Outer radius $a$ (µm)' if k=='radius' else 'Wavelength (nm)',ylabel='Conversion efficiency $\\eta$ (%)'); a.legend(frameon=False,loc='lower center' if k=='wavelength' else 'upper right')
for ext in ["png","pdf","svg"]: f.savefig(out/f"figure2_legend_center.{ext}",dpi=400)
