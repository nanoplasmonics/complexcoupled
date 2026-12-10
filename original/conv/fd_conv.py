import json, numpy as np
from fdmm import run
rows=[]
for f in (4,2,1.5,1,0.75,0.5,0.35,0.25):
    o=run(h_in=0.001*f,h_out=0.020*f,h_pml=0.005*f,h_if=0.005*f)
    rows.append([f,o["nodes"],o["wire_neff"].real,o["wire_neff"].imag,o["eta_analytic"],o["eta_solved"]])
    json.dump(rows,open("fd_conv.json","w"))
