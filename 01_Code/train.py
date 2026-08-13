"""
train.py — Physics-Informed Neural Operator (PINO / spectral FNO) accelerating a
validated high-fidelity Burgers solver.

Runs in resumable chunks so training can accumulate across invocations:
    CHUNK=200 python3 train.py        # trains 200 more Adam steps, checkpoints
    FINAL=1  python3 train.py         # evaluates + writes figures/animation/metrics

Operator learns a BIG-STEP residual map G: u(t)->u(t+DT)-u(t) (one big step replaces
SUB solver substeps). Residual prediction + noise injection + 2-step unrolled training
=> stable autoregressive rollout. Loss = data (vs solver) + Burgers physics residual.
Acceleration measured as batched multi-condition inference vs a serial solver
(the client's use case: "instantly predict evolution across different conditions").
Reproducible via fixed seed.
"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath("../../_shared"))
import mlkit as mk
import autograd.numpy as anp
import matplotlib.pyplot as plt
import solver as SOLV

SEED=7; np.random.seed(SEED); mk.use_style()
FIG="../figures"; ANI="../animations"; RES="../results"
for d in (FIG,ANI,RES): os.makedirs(d,exist_ok=True)
CKPT=f"{RES}/params.npz"
CHUNK=int(os.environ.get("CHUNK","200")); FINAL=os.environ.get("FINAL","0")=="1"

# ---------------- problem ----------------
N=48; L=1.0; dx=L/N; nu=0.03
dt_fine=5e-4; SUB=12; DT=SUB*dt_fine
x=np.linspace(0,L,N,endpoint=False)
modes=12; width=14; nlayers=2

def rand_ic(rng):
    u=np.zeros(N)
    for k in range(1,5):
        a=rng.uniform(-1,1); ph=rng.uniform(0,2*np.pi); u+=a*np.sin(2*np.pi*k*x+ph)/k
    return 0.8*u/(np.max(np.abs(u))+1e-9)

def big_step_solver(u):
    uu=u.copy()
    for _ in range(SUB): uu=SOLV.burgers_step(uu,dx,dt_fine,nu)
    return uu

# ---------------- data (deterministic) ----------------
rng=np.random.RandomState(SEED)
K=12; M=12; H=3
seqs=[]
for _ in range(K):
    u=rand_ic(rng); traj=[u.copy()]
    for _ in range(M): u=big_step_solver(u); traj.append(u.copy())
    seqs.append(np.array(traj))
seqs=np.array(seqs)
starts=[]; futures=[]
for i in range(K):
    for s0 in range(0,M-H+1):
        starts.append(seqs[i,s0]); futures.append(seqs[i,s0+1:s0+1+H])
Xtr=np.array(starts); Ftr=np.array(futures)
_sub=rng.permutation(len(Xtr))[:80]; Xtr=Xtr[_sub]; Ftr=Ftr[_sub]
teX=[]; teY=[]
for i in range(K):
    for s0 in range(M): teX.append(seqs[i,s0]); teY.append(seqs[i,s0+1])
teX=np.array(teX); teY=np.array(teY)
sel=rng.permutation(len(teX))[:60]; Xte=teX[sel]; Yte=teY[sel]; ntr=len(Xtr)

Fc,Fs=mk.dft_matrices(N,modes,L)
Ptmpl=mk.init_spectral_operator(N,modes,width,nlayers,seed=SEED)
noise=0.04
def _phys(pred,prev):
    umid=0.5*(pred+prev)
    ux=(anp.concatenate([umid[:,1:],umid[:,:1]],1)-anp.concatenate([umid[:,-1:],umid[:,:-1]],1))/(2*dx)
    uxx=(anp.concatenate([umid[:,1:],umid[:,:1]],1)-2*umid+anp.concatenate([umid[:,-1:],umid[:,:-1]],1))/dx**2
    return (pred-prev)/DT+umid*ux-nu*uxx
def loss(P):
    u=Xtr+noise*np.random.RandomState(0).randn(*Xtr.shape)
    data=0.0; phys=0.0
    for h in range(H):
        pred=u+mk.spectral_forward(P,u,x,Fc,Fs,N)
        data=data+anp.mean((pred-Ftr[:,h])**2); phys=phys+anp.mean(_phys(pred,u)**2)
        u=pred
    return data/H+0.03*phys/H

t0=time.time()
P,hist,tot=mk.resume_adam(loss,Ptmpl,CKPT,chunk=(0 if FINAL else CHUNK),lr=5e-3)
dt_train=time.time()-t0
if not FINAL:
    print(f"[01] trained to step {tot}  loss={hist[-1]:.5e}  ({dt_train:.1f}s this chunk)")
    sys.exit(0)

# ============================ FINAL: eval + figures ============================
def op_step(u): return u+mk.spectral_forward(P,u,x,Fc,Fs,N)
pred_te=op_step(Xte); onestep_rl2=mk.rel_l2(Yte,pred_te); onestep_rmse=mk.rmse(Yte,pred_te)

roll=6
u0=rand_ic(np.random.RandomState(202))
hf=[u0.copy()]; u=u0.copy()
for _ in range(roll): u=big_step_solver(u); hf.append(u.copy())
hf=np.array(hf)
no=[u0.copy()]; u=u0.copy().reshape(1,-1)
for _ in range(roll): u=op_step(u); no.append(u[0].copy())
no=np.array(no); roll_rl2=mk.rel_l2(hf,no)

def steep(u): return np.max(np.abs((np.roll(u,-1)-u)/dx))
thr=np.percentile([steep(hf[i]) for i in range(roll+1)],60)
hy=[u0.copy()]; u=u0.copy(); switches=0
for _ in range(roll):
    if steep(u)>thr: u=big_step_solver(u); switches+=1
    else: u=op_step(u.reshape(1,-1))[0]
    hy.append(u.copy())
hy=np.array(hy); hybrid_rl2=mk.rel_l2(hf,hy)

B=128
ic=np.array([rand_ic(np.random.RandomState(1000+i)) for i in range(B)])
t0=time.time(); sol=ic.copy()
for _ in range(roll): sol=np.array([big_step_solver(s) for s in sol])
solver_time=time.time()-t0
t0=time.time(); op=ic.copy()
for _ in range(roll): op=op_step(op)
op_time=time.time()-t0
speedup=solver_time/max(op_time,1e-9)
solT=[ic.copy()];s2=ic.copy()
for _ in range(roll): s2=np.array([big_step_solver(k) for k in s2]);solT.append(s2.copy())
oT=[ic.copy()];o2=ic.copy()
for _ in range(roll): o2=op_step(o2);oT.append(o2.copy())
batch_rl2=mk.rel_l2(np.array(solT),np.array(oT))

tt=np.arange(roll+1)*DT
fig,ax=plt.subplots(figsize=(7,4))
ax.semilogy(np.arange(len(hist))*2,hist,color=mk.ACCENT)
ax.set_xlabel("Adam step"); ax.set_ylabel("PINO loss (data+physics)")
ax.set_title(f"Training convergence — {tot} steps"); mk.brand_footer(fig)
mk.savefig(fig,f"{FIG}/fig01_training_curve.png")

fig,axs=plt.subplots(1,3,figsize=(13,3.6))
for j,axi in zip([0,1,2],axs):
    axi.plot(x,Xte[j],'--',color="#94a3b8",label="u(t)")
    axi.plot(x,Yte[j],color=mk.GOOD,label="solver u(t+DT)")
    axi.plot(x,pred_te[j],color=mk.ACCENT2,label="PINO")
    axi.set_xlabel("x")
axs[0].legend(fontsize=8); axs[1].set_title(f"One-step operator (rel L2={onestep_rl2:.2e})")
mk.brand_footer(fig); mk.savefig(fig,f"{FIG}/fig02_onestep_samples.png")

fig,axs=plt.subplots(1,3,figsize=(13,4))
im0=axs[0].imshow(hf.T,aspect="auto",origin="lower",extent=[0,tt[-1],0,L],cmap="magma")
axs[0].set_title("High-fidelity solver"); axs[0].set_xlabel("t"); axs[0].set_ylabel("x")
im1=axs[1].imshow(no.T,aspect="auto",origin="lower",extent=[0,tt[-1],0,L],cmap="magma")
axs[1].set_title("PINO rollout"); axs[1].set_xlabel("t")
im2=axs[2].imshow(np.abs(hf-no).T,aspect="auto",origin="lower",extent=[0,tt[-1],0,L],cmap="viridis")
axs[2].set_title(f"|error| (final rel L2={roll_rl2:.2e})"); axs[2].set_xlabel("t")
for im,a in zip((im0,im1,im2),axs): fig.colorbar(im,ax=a,fraction=0.046)
mk.brand_footer(fig); mk.savefig(fig,f"{FIG}/fig03_rollout_spacetime.png")

fig,ax=plt.subplots(figsize=(7,4))
ax.plot(x,hf[-1],color=mk.GOOD,label="solver (truth)")
ax.plot(x,no[-1],'--',color=mk.ACCENT2,label=f"pure PINO (rl2={roll_rl2:.1e})")
ax.plot(x,hy[-1],':',color=mk.ACCENT,label=f"hybrid (rl2={hybrid_rl2:.1e})")
ax.legend(); ax.set_xlabel("x"); ax.set_title(f"Hybrid trigger — {switches}/{roll} solver corrections")
mk.brand_footer(fig); mk.savefig(fig,f"{FIG}/fig04_hybrid_pipeline.png")

fig,ax=plt.subplots(figsize=(7,4))
eg=[mk.rel_l2(hf[i],no[i]) for i in range(roll+1)]; eh=[mk.rel_l2(hf[i],hy[i]) for i in range(roll+1)]
ax.plot(tt,eg,'-o',ms=3,color=mk.ACCENT2,label="pure PINO"); ax.plot(tt,eh,'-o',ms=3,color=mk.ACCENT,label="hybrid")
ax.set_xlabel("t"); ax.set_ylabel("rel L2 vs solver"); ax.legend(); ax.set_title("Error growth over rollout")
mk.brand_footer(fig); mk.savefig(fig,f"{FIG}/fig05_error_growth.png")

fig,ax=plt.subplots(figsize=(7,4))
ax.bar([f"HF solver\n({B} cases serial)","PINO\n(batched)"],[solver_time*1e3,op_time*1e3],color=[mk.BAD,mk.GOOD])
ax.set_ylabel("wall time [ms]"); ax.set_title(f"Batched inference: {speedup:.1f}x faster (rel L2={batch_rl2:.1e})")
for i,v in enumerate([solver_time*1e3,op_time*1e3]): ax.text(i,v,f"{v:.1f}",ha="center",va="bottom")
mk.brand_footer(fig); mk.savefig(fig,f"{FIG}/fig06_speedup.png")

tmp=mk.gif_frames_dir("p01")
for i in range(roll+1):
    fig,ax=plt.subplots(figsize=(6,3.5))
    ax.plot(x,hf[i],color=mk.GOOD,label="solver"); ax.plot(x,no[i],'--',color=mk.ACCENT2,label="PINO")
    ax.set_ylim(-1.0,1.0); ax.set_xlabel("x"); ax.legend(loc="upper right")
    ax.set_title(f"Burgers propagation  t={tt[i]:.3f}"); mk.savefig(fig,f"{tmp}/frame_{i:03d}.png")
mk.make_gif(tmp,f"{ANI}/burgers_propagation.gif",fps=6)

mk.save_metrics(f"{RES}/metrics.json",{
 "project":"01_PINO_Burgers","seed":SEED,"N":N,"modes":modes,"width":width,"layers":nlayers,
 "nu":nu,"dt_fine":dt_fine,"substeps_per_bigstep":SUB,"DT":round(DT,4),"train_pairs":int(ntr),
 "total_adam_steps":int(tot),"onestep_rel_l2":round(onestep_rl2,4),"onestep_rmse":round(onestep_rmse,4),
 "rollout_steps":roll,"rollout_rel_l2_pure":round(roll_rl2,4),"rollout_rel_l2_hybrid":round(hybrid_rl2,4),
 "hybrid_solver_calls":int(switches),"batch_conditions":B,"solver_time_ms":round(solver_time*1e3,2),
 "operator_time_ms":round(op_time*1e3,2),"speedup_x":round(speedup,1),"batch_rel_l2":round(batch_rl2,4),
 "final_loss":round(hist[-1],6)})
print("FINAL 01 | steps=%d onestep=%.2e rollout=%.2e hybrid=%.2e switches=%d speedup=%.1fx batch=%.2e"%(
 tot,onestep_rl2,roll_rl2,hybrid_rl2,switches,speedup,batch_rl2))
