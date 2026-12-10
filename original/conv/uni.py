from fdmm import run
for h in (0.008,0.004,0.002,0.001):
    run(h_in=h,h_out=h,h_pml=h,h_if=h)
