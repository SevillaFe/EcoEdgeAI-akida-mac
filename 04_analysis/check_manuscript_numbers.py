"""Cross-check: every value produced by compute_results.py that the manuscript reports must appear in the .tex."""
import sys, pandas as pd, re
tex=open(sys.argv[1]).read(); R=sys.argv[2]
miss=[]
def chk(v, fmt, ctx):
    s=fmt.format(v)
    if s not in tex: miss.append((ctx,s))
E=pd.read_csv(f"{R}/error_metrics.csv"); T=pd.read_csv(f"{R}/error_paired_tests.csv"); B=pd.read_csv(f"{R}/error_by_steering_bin.csv")
for _,r in E[E.model!="baseline"].iterrows():
    for c,f in [("mse","{:.4f}"),("mse_ci_lo","{:.4f}"),("mse_ci_hi","{:.4f}"),("mae","{:.3f}"),("mae_deg","{:.2f}"),("r2","{:.3f}")]:
        chk(r[c],f,f"err {r.model} {r.variant} {c}")
z=E[E.variant=="constant_zero"].iloc[0]; chk(z.mse,"{:.4f}","zero mse"); chk(z.mae_deg,"{:.2f}","zero maedeg")
for _,r in T.iterrows():
    for c in ["dmse_pct","ci_lo","ci_hi"]: chk(r[c],"{:.1f}",f"test {r.model} {r.comparison} {c}")
for _,r in B.iterrows():
    for c in ["mae_deg_fp32","mae_deg_akida"]: chk(r[c],"{:.2f}",f"bin {r.model} {r.bin} {c}")
RP=pd.read_csv(f"{R}/energy_rpi5.csv")
for _,r in RP.iterrows():
    for c in ["gross_mwh_1k","gross_mwh_1k_min","gross_mwh_1k_max","net_mwh_1k","net_mwh_1k_min","net_mwh_1k_max","idle_w","incr_power_w","lat_ms_mean","lat_ms_p95"]:
        chk(r[c],"{:.2f}",f"rpi5 {r.model} {r.backend} {c}")
    chk(r.gross_mwh_1k*0.42,"{:.2f}",f"co2 gross {r.model} {r.backend}"); chk(r.net_mwh_1k*0.42,"{:.2f}",f"co2 net {r.model} {r.backend}")
Q=pd.read_csv(f"{R}/akida_vs_cpu_ratios.csv")
for _,r in Q[Q.metric.isin(["gross_mwh_1k","net_mwh_1k"])].iterrows():
    for c in ["ratio","ci_lo","ci_hi"]: chk(r[c],"{:.2f}",f"ratio {r.model} {r.metric} {c}")
M=pd.read_csv(f"{R}/energy_mac_pm.csv")
for _,r in M.iterrows():
    for c in ["gross_mwh_1k","power_w","lat_ms_mean","lat_ms_p95"]: chk(r[c],"{:.2f}",f"mac {r.model} {r.mode} {r.device} {c}")
BR=pd.read_csv(f"{R}/bridge_mac.csv")
for _,r in BR.iterrows():
    chk(r.original_protocol,"{:.1f}",f"bridge initial {r.model}")
    for c in ["predict_cc_net_cg","direct_cc_net_cg","predict_pm_gpu","direct_pm_gpu"]: chk(r[c],"{:.2f}",f"bridge {r.model} {c}")
    chk(r.predict_over_direct_gpu,"{:.1f}",f"ratio gpu {r.model}")
EER=pd.read_csv(f"{R}/eer.csv")
for _,r in EER.iterrows():
    chk(r.eer_gross,"{:.2f}",f"eer gross {r.model} {r.backend}"); chk(r.eer_net,"{:.2f}",f"eer net {r.model} {r.backend}")
C=pd.read_csv(f"{R}/codecarbon_vs_powermetrics.csv")
for _,r in C.iterrows():
    for c,f in [("cc_idle_cpu_gpu_w","{:.2f}"),("pm_idle_w","{:.2f}"),("cc_net_cg","{:.2f}"),("pm_net","{:.2f}"),("net_diff_pct","{:.1f}")]: chk(r[c],f,f"cc {r.model} {r['mode']} {r.device} {c}")
print("missing:",len(miss))
for m in miss: print("  ",m)
