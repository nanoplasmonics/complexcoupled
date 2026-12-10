import json
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
from scipy.interpolate import PchipInterpolator
p=Path(__file__).resolve().parents[1]; out=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'legend.fontsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777777','axes.linewidth':.65,'xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#dddddd','grid.linewidth':.6,'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42})
blue='#2875ce'; orange='#ed6530'
def setup():
 f,ax=plt.subplots(1,2,figsize=(7,2.57)); f.subplots_adjust(left=.105,right=.98,bottom=.20,top=.87,wspace=.30)
 for a,l in zip(ax,'ab'): f.text(a.get_position().x0,.89,f'({l})',fontweight='bold',va='bottom',ha='left'); a.tick_params(length=3,width=.65)
 return f,ax
def save(f,n):
 for e in ['png','svg','pdf']: f.savefig(out/f'figure{n}_aligned.{e}',dpi=400)
f,(a,b)=setup(); ref=np.array([3.048651587,.016616724,.000418523611189642]); cc=np.array([3.049846518,.016810537,.000414683051919932]); a.plot(range(3),100*(cc/ref-1),'o',color=blue); a.set_xticks(range(3),['Phase','Decay','Reflectance']); a.set(ylabel='Relative difference (%)',ylim=(-1.4,3.6),xlim=(-.4,2.4)); a.axhline(0,color='.6',lw=.7)
i=a.inset_axes([.04,.64,.43,.32]); i.set(xlim=(-20,348),ylim=(-310,310)); i.axis('off'); xx=[0,164,164,328]; yy=[270,270,232,232]; i.add_patch(Polygon(list(zip(xx,yy))+list(zip(xx[::-1],-np.array(yy[::-1]))),facecolor='.72',edgecolor='black',lw=.65)); i.text(164,0,'Si',ha='center',va='center');
j=a.inset_axes([.61,.64,.34,.32]); j.set(xlim=(-600,600),ylim=(-600,600),aspect='equal',xticks=[],yticks=[]); j.set_facecolor('.94'); j.add_patch(Rectangle((-250,-110),500,220,facecolor='.72',edgecolor='black',lw=.65)); j.text(0,340,'SiO$_2$',ha='center',va='center',fontsize=8.5); j.spines[['top','right']].set_visible(True)
r=pd.read_csv(p/'files/ccmt_reflection_complete.csv').sort_values('wavelength_nm'); w=np.linspace(1540,1610,2801); b.plot(w,PchipInterpolator(r.wavelength_nm,r.R_uniform)(w),'--',color=orange,lw=1.2,label='Uniform'); b.plot(r.wavelength_nm,r.R_apodized,color=blue,lw=1.5,label='Apodized'); b.set(xlabel='Wavelength (nm)',ylabel='Reflectance',xlim=(1540,1610),ylim=(0,1.05)); b.legend(frameon=False,loc='upper left'); save(f,3)
