import json,re,io
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import cairosvg
from PIL import Image
p=Path(__file__).resolve().parents[1]; out=Path(__file__).parent
fs=8.5
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':fs,'axes.labelsize':fs,'legend.fontsize':fs,'xtick.labelsize':fs,'ytick.labelsize':fs,'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777777','axes.linewidth':.65,'xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#dddddd','grid.linewidth':.6,'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42})
f,(a,b)=plt.subplots(1,2,figsize=(7,2.57)); f.subplots_adjust(left=.055,right=.98,bottom=.20,top=.87,wspace=.35)
for ax,l in zip((a,b),'ab'):
    f.text(ax.get_position().x0, .89, f'({l})', fontweight='bold', va='bottom', ha='left')
    ax.tick_params(length=3,width=.65)
# Set schematic lettering in SVG units to match the physical plot font.
width=a.get_position().width*7
size=fs*1440/(72*width)
s=(p/'fig1_blue_silica_final.svg').read_text(); s=re.sub(r'font-size="\d+"',f'font-size="{size:.4f}"',s)
# Keep the enlarged z label within the original viewbox.
s=s.replace('x="1364"','x="1380"')
(out/'schematic_uniform.svg').write_text(s)
im=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=s.encode(),output_width=2400)))
a.imshow(im); a.set_axis_off()
d={r['N']:r for name in ['stable_conv','low_basis_extended'] for line in (p/f'recalculated/{name}.jsonl').open() if (r:=json.loads(line))['N']>=4}; d=[d[n] for n in sorted(d)]
for k,c,ls in [('analytic','#2875ce','-'),('solved','#ed6530','--')]: b.plot([r['N'] for r in d],[r[k][0] for r in d],ls,color=c,lw=1.5,marker='o' if k=='solved' else None,ms=3,label={'analytic':'Analytical SPP','solved':'Solved SPP'}[k])
b.set(xlabel='Number of basis functions $N$',ylabel='Conversion efficiency $\\eta$ (%)',xscale='log',ylim=(60,100)); b.legend(frameon=False,loc='lower right'); b.set_xticks([4,10,100,800],labels=['4','10','100','800']); b.xaxis.set_minor_formatter(mt.NullFormatter())
for ext in ['png','pdf','svg']: f.savefig(out/f'figure1_aligned.{ext}',dpi=400)
