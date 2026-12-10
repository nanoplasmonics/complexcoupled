"""Draw Fig. 2(a) from fig2a.csv, with no interpolation or smoothing.

Recovered from the session notebook: data handling from the cell 'Redraw Fig. 2(a) with a
residual panel' (d0, d1) and every plotting line from the final cell 'Label methods by
expanded fields' (8 Dec 2026, 20:55), which drew recovered/fig2a.png.
The session's private style helpers (apply_figure_style, panel_letter) are replaced here by
plain matplotlib settings with the same sizes (9/8/7 pt, 400 dpi, tight bounding box,
outward ticks, left and bottom spines only). That replacement is the only change, so the
output can differ from recovered/fig2a.png in small details of the frame and letter placement.

Usage: python fig2a_plot.py [data.csv] [out.png]
"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src=sys.argv[1] if len(sys.argv)>1 else 'recovered/fig2a.csv'
dst=sys.argv[2] if len(sys.argv)>2 else 'fig2a.png'
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'xtick.direction':'out','ytick.direction':'out','axes.spines.top':False,'axes.spines.right':False,
    'legend.frameon':False,'savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42})

R=np.loadtxt(src,delimiter=',',skiprows=1); N=R[:,0]
d0=abs(R[:,1]-R[:,2]); d1=abs(R[:,3]-R[:,4])            # |eta_analytic - eta_solved|
bl,g,gr='#2b5fa8','#8a8a8a','#9a9a9a'

fig,(a,b)=plt.subplots(2,1,figsize=(4.2,4.8),sharex=True,gridspec_kw=dict(height_ratios=[1.8,1],hspace=.1))
# Methods:
# 1. Efficiency of coupling from the 164 nm silver-wire plasmon to the TM01 mode of the 342 nm silica fibre at 633 nm, radial PML, for N = 80-800.
# 2. Each efficiency is computed with the incident plasmon as the analytic mode and as the mode solved in the basis.
# 3. Grey: only the transverse field H_phi is expanded and E_z is obtained by dividing by the permittivity; blue: E_z is also expanded in the basis.
# 4. Panel b: absolute difference between the analytic-plasmon and solved-plasmon efficiencies, on a log scale.
# 5. The FDTD line is the value given in the submitted manuscript (Ref. [21]).
a.axhspan(95,97,color='#f0f0f0',lw=0,zorder=0); a.text(805,96.92,'96 ± 1%',ha='right',va='top',fontsize=7,color=g)
a.axhline(95,color=g,ls=':',lw=1); a.text(805,94.92,'FDTD [21]',ha='right',va='top',fontsize=7,color=g)
T,TL='transverse field expanded','transverse and longitudinal expanded'
a.plot(N,R[:,1],'-',color=gr,lw=1.2,label=T+', analytic SPP'); a.plot(N,R[:,2],'--',color=gr,lw=1.2,label=T+', solved SPP')
a.plot(N,R[:,3],'-',color=bl,lw=2,label=TL+', analytic SPP'); a.plot(N,R[:,4],'o',mfc='w',mec=bl,ms=3.5,mew=1,label=TL+', solved SPP')
a.legend(loc='upper right',fontsize=7,handlelength=1.8)
a.set_ylim(93.5,101.8); a.set_yticks([94,96,98,100]); a.set_ylabel('Efficiency η (%)')
a.text(232,93.6,'↓ 59%',color=gr,fontsize=7,va='bottom')
b.semilogy(N,d0,'-',color=gr,lw=1.2,label='transverse'); b.semilogy(N,d1,'-',color=bl,lw=2,label='transverse and longitudinal')
b.set_ylim(1e-4,1e2); b.set_yticks([1e-4,1e-2,1,100]); b.set_yticklabels(['0.0001','0.01','1','100'])
b.set_ylabel('|η$_{\\rm analytic}$ − η$_{\\rm solved}$| (%)',fontsize=8); b.set_xlabel('Number of basis functions N'); b.set_xlim(60,820); b.legend(loc='lower left',ncol=2)
for ax,l in ((a,'a'),(b,'b')): ax.text(-.18,1.02,l,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom')
fig.savefig(dst); plt.close(fig); print('wrote',dst)
