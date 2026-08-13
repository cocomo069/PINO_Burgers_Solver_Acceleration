"""
mlkit.py  —  Shared toolkit for the "Machine Learning Projects" portfolio.
Author: Taimoor Amin / Scientific ML.

Provides:
  * SciML matplotlib brand style (dark, technical).
  * Autograd-based MLP + Adam optimizer (framework-light, fully reproducible on CPU).
  * Metrics helpers (rmse, mae, r2, accuracy).
  * Figure + GIF animation helpers.
  * A reportlab-based PDF report generator.
  * JSON metrics I/O.

Everything is CPU-only and deterministic given a fixed seed, so results reproduce exactly.
"""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

# ----------------------------------------------------------------------------- style
# Two themes: "paper" (LaTeX/publication, white, serif) = default, and "dark".
# Each project also gets a distinct accent so figures don't all look identical.
import os as _os
PALETTE_PAPER = ["#2b6cb0","#dd6b20","#2f855a","#c53030","#6b46c1","#0987a0","#b7791f","#97266d"]
PALETTE_DARK  = ["#22d3ee","#f59e0b","#34d399","#f87171","#a855f7","#60a5fa","#fbbf24","#fb7185"]
_ACCENTS_PAPER = ["#2b6cb0","#0987a0","#6b46c1","#2f855a","#b7791f","#c53030","#97266d","#00695c",
                  "#3949ab","#00838f","#5d4037","#ad1457","#1565c0","#4527a0","#2e7d32","#c62828",
                  "#6a1b9a","#00796b","#283593","#8e24aa","#ef6c00","#37474f","#4e342e","#01579b","#880e4f"]
# module-level colors (rebound by use_style)
ACCENT="#2b6cb0"; ACCENT2="#dd6b20"; ACCENT3="#6b46c1"; GOOD="#2f855a"; BAD="#c53030"
INK="#1a202c"; BG="#ffffff"; PANEL="#ffffff"; GRID="#cbd5e0"
SEQ_CMAP="viridis"; DIV_CMAP="RdBu_r"; FIELD_CMAP="inferno"

def project_accent(key):
    """Deterministic distinct accent color per project id (e.g. '07_...')."""
    try: idx=int(str(key).split("_")[0])-1
    except Exception: idx=abs(hash(str(key)))
    return _ACCENTS_PAPER[idx % len(_ACCENTS_PAPER)]

def use_style(style=None, accent=None):
    """Apply a theme. style in {'paper','dark'}; defaults to $MLK_STYLE or 'paper'.
    Optionally override the primary accent (e.g. per project)."""
    global ACCENT,ACCENT2,ACCENT3,GOOD,BAD,INK,BG,PANEL,GRID,SEQ_CMAP,DIV_CMAP,FIELD_CMAP
    style=style or _os.environ.get("MLK_STYLE","paper")
    if accent is None:
        try:
            import re as _re
            base=_os.path.basename(_os.path.dirname(_os.getcwd()))  # project dir (parent of src)
            if _re.match(r"^\d\d_",base): accent=project_accent(base)
        except Exception: pass
    if style=="dark":
        BG="#0b1220"; PANEL="#0f172a"; GRID="#1e293b"; INK="#e5e7eb"
        ACCENT,ACCENT2,ACCENT3,GOOD,BAD="#22d3ee","#f59e0b","#a855f7","#34d399","#f87171"
        cyc=PALETTE_DARK; SEQ_CMAP,DIV_CMAP,FIELD_CMAP="viridis","RdBu_r","magma"
        plt.rcParams.update({
            "figure.facecolor":BG,"axes.facecolor":PANEL,"savefig.facecolor":BG,
            "axes.edgecolor":GRID,"axes.labelcolor":INK,"text.color":INK,
            "xtick.color":INK,"ytick.color":INK,"grid.color":GRID,
            "font.family":"monospace","axes.grid":True,"grid.alpha":0.35})
    else:  # paper / LaTeX
        BG="#ffffff"; PANEL="#ffffff"; GRID="#d9dee6"; INK="#1a202c"
        ACCENT,ACCENT2,ACCENT3,GOOD,BAD="#2b6cb0","#dd6b20","#6b46c1","#2f855a","#c53030"
        cyc=PALETTE_PAPER; SEQ_CMAP,DIV_CMAP,FIELD_CMAP="viridis","RdBu_r","inferno"
        plt.rcParams.update({
            "figure.facecolor":BG,"axes.facecolor":PANEL,"savefig.facecolor":BG,
            "axes.edgecolor":"#334155","axes.labelcolor":INK,"text.color":INK,
            "xtick.color":"#334155","ytick.color":"#334155","grid.color":GRID,
            "font.family":"serif","font.serif":["DejaVu Serif","Times New Roman","serif"],
            "mathtext.fontset":"cm","axes.grid":True,"grid.alpha":0.5,"grid.linewidth":0.6,
            "axes.spines.top":False,"axes.spines.right":False})
    if accent:
        ACCENT=accent; cyc=[accent]+[c for c in cyc if c!=accent]
    plt.rcParams.update({
        "axes.titlesize":13,"axes.titleweight":"bold","axes.labelsize":11,"font.size":11,
        "figure.dpi":120,"savefig.dpi":150,"lines.linewidth":2.0,
        "axes.prop_cycle":plt.cycler(color=cyc)})

def savefig(fig, path, tight=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight: fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path

def brand_footer(fig, txt=None):
    """No-op (branding removed by request). Kept for call compatibility."""
    return

# ----------------------------------------------------------------------------- metrics
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def mae(a, b):  return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))
def r2(a, b):
    a=np.asarray(a); b=np.asarray(b)
    ss_res=np.sum((a-b)**2); ss_tot=np.sum((a-np.mean(a))**2)+1e-30
    return float(1-ss_res/ss_tot)
def rel_l2(a, b):
    a=np.asarray(a); b=np.asarray(b)
    return float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-30))
def accuracy(y, yhat): return float(np.mean(np.asarray(y)==np.asarray(yhat)))

# ----------------------------------------------------------------------------- autograd MLP
try:
    import autograd.numpy as anp
    from autograd import grad
    HAS_AUTOGRAD = True
except Exception:
    HAS_AUTOGRAD = False
    anp = np

def init_mlp(layers, seed=0, scale=None):
    """Xavier-init params for an MLP given a list of layer sizes."""
    rng = np.random.RandomState(seed)
    params = []
    for nin, nout in zip(layers[:-1], layers[1:]):
        s = scale if scale is not None else np.sqrt(2.0/(nin+nout))
        W = rng.randn(nin, nout)*s
        b = np.zeros(nout)
        params.append((W, b))
    return params

def mlp_forward(params, x, act=None):
    if act is None: act = anp.tanh
    h = x
    for i,(W,b) in enumerate(params):
        h = anp.dot(h, W) + b
        if i < len(params)-1:
            h = act(h)
    return h

def _flatten(params):
    flat=[]; shapes=[]
    for W,b in params:
        shapes.append((W.shape,b.shape))
        flat.append(W.ravel()); flat.append(b.ravel())
    return np.concatenate(flat), shapes

def _unflatten(vec, shapes):
    params=[]; i=0
    for Ws,bs in shapes:
        nW=int(np.prod(Ws)); nb=int(np.prod(bs))
        W=vec[i:i+nW].reshape(Ws); i+=nW
        b=vec[i:i+nb].reshape(bs); i+=nb
        params.append((W,b))
    return params

def adam_train(loss_fn, params, steps=2000, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8,
               log_every=0, clip=None):
    """Generic Adam loop. loss_fn(params)->scalar (autograd-differentiable).
    Returns (params, history)."""
    assert HAS_AUTOGRAD, "autograd required"
    g = grad(loss_fn)
    m=[ (np.zeros_like(W), np.zeros_like(b)) for W,b in params ]
    v=[ (np.zeros_like(W), np.zeros_like(b)) for W,b in params ]
    hist=[]
    for t in range(1, steps+1):
        gr = g(params)
        newp=[]
        for i,((W,b),(gW,gb)) in enumerate(zip(params,gr)):
            if clip is not None:
                gW=np.clip(gW,-clip,clip); gb=np.clip(gb,-clip,clip)
            mW,mb=m[i]; vW,vb=v[i]
            mW=b1*mW+(1-b1)*gW; mb=b1*mb+(1-b1)*gb
            vW=b2*vW+(1-b2)*gW**2; vb=b2*vb+(1-b2)*gb**2
            m[i]=(mW,mb); v[i]=(vW,vb)
            mWh=mW/(1-b1**t); mbh=mb/(1-b1**t)
            vWh=vW/(1-b2**t); vbh=vb/(1-b2**t)
            W=W-lr*mWh/(np.sqrt(vWh)+eps)
            b=b-lr*mbh/(np.sqrt(vbh)+eps)
            newp.append((W,b))
        params=newp
        if t==1 or t%max(1,steps//200)==0:
            hist.append(float(loss_fn(params)))
        if log_every and (t%log_every==0 or t==1):
            print(f"  step {t:5d}  loss {loss_fn(params):.6e}")
    return params, hist

# ----------------------------------------------------------------------------- standardize
class Scaler:
    def fit(self,X):
        self.mu=np.mean(X,0); self.sd=np.std(X,0)+1e-12; return self
    def t(self,X): return (X-self.mu)/self.sd
    def inv(self,X): return X*self.sd+self.mu

# ----------------------------------------------------------------------------- animation
def make_gif(frames_dir, out_path, pattern="frame_%03d.png", fps=12):
    import imageio.v2 as imageio, glob, shutil
    files=sorted(glob.glob(os.path.join(frames_dir,"*.png")))
    if not files: raise RuntimeError("no frames")
    imgs=[imageio.imread(f) for f in files]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    imageio.mimsave(out_path, imgs, fps=fps, loop=0)
    try: shutil.rmtree(frames_dir)
    except Exception: pass
    return out_path

def gif_frames_dir(tag):
    """Return a scratch frames dir in sandbox /tmp (mounted drive forbids deletes)."""
    import tempfile
    d=os.path.join(tempfile.gettempdir(),"mlkit_frames_"+tag)
    if os.path.exists(d):
        import shutil; 
        try: shutil.rmtree(d)
        except Exception: pass
    os.makedirs(d,exist_ok=True); return d

# ----------------------------------------------------------------------------- metrics IO
def save_metrics(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def _c(o):
        import numpy as _np
        if isinstance(o,(_np.floating,)): return float(o)
        if isinstance(o,(_np.integer,)): return int(o)
        if isinstance(o,_np.ndarray): return o.tolist()
        return o
    with open(path,"w") as f: json.dump(d,f,indent=2,default=_c)
    return path

def load_metrics(path):
    with open(path) as f: return json.load(f)

# ----------------------------------------------------------------------------- PDF report
def build_pdf_report(out_path, title, subtitle, sections, figures, metrics_table,
                     author="Taimoor Amin"):
    """
    sections: list of (heading, paragraph_text)
    figures:  list of (path, caption)
    metrics_table: list of (label, value)  -> rendered as a table
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                     Table, TableStyle, HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    styles=getSampleStyleSheet()
    H=ParagraphStyle("H",parent=styles["Title"],fontName="Helvetica-Bold",
                     fontSize=20,textColor=colors.HexColor("#0f172a"),spaceAfter=4)
    SUB=ParagraphStyle("SUB",parent=styles["Normal"],fontSize=10.5,
                       textColor=colors.HexColor("#0891b2"),spaceAfter=2)
    HD=ParagraphStyle("HD",parent=styles["Heading2"],fontName="Helvetica-Bold",
                      fontSize=13,textColor=colors.HexColor("#0e7490"),spaceBefore=10,spaceAfter=4)
    BODY=ParagraphStyle("BODY",parent=styles["Normal"],fontSize=10,leading=15,
                        alignment=TA_LEFT,textColor=colors.HexColor("#1e293b"))
    CAP=ParagraphStyle("CAP",parent=styles["Normal"],fontSize=8.5,
                       textColor=colors.HexColor("#64748b"),spaceBefore=2,spaceAfter=10)
    story=[]
    story.append(Paragraph(title,H))
    story.append(Paragraph(subtitle,SUB))
    story.append(Paragraph(author,CAP))
    story.append(HRFlowable(width="100%",color=colors.HexColor("#22d3ee"),thickness=1.5))
    story.append(Spacer(1,8))
    if metrics_table:
        data=[["Metric","Value"]]+[[str(k),str(v)] for k,v in metrics_table]
        t=Table(data,colWidths=[7*cm,7*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0f172a")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f1f5f9"),colors.white]),
            ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")),
            ("TEXTCOLOR",(0,1),(-1,-1),colors.HexColor("#1e293b")),
            ("PADDING",(0,0),(-1,-1),5),
        ]))
        story.append(Paragraph("Key Results",HD)); story.append(t); story.append(Spacer(1,6))
    for hd,txt in sections:
        story.append(Paragraph(hd,HD))
        story.append(Paragraph(txt,BODY))
    for path,cap in figures:
        if not os.path.exists(path): continue
        try:
            from PIL import Image as PILImage
            w,h=PILImage.open(path).size
            maxw=16*cm; scale=min(1.0,maxw/w); iw=w*scale; ih=h*scale
            story.append(Spacer(1,6)); story.append(Image(path,width=iw,height=ih))
            story.append(Paragraph(cap,CAP))
        except Exception: pass
    doc=SimpleDocTemplate(out_path,pagesize=A4,topMargin=1.4*cm,bottomMargin=1.4*cm,
                          leftMargin=1.6*cm,rightMargin=1.6*cm,title=title,author=author)
    doc.build(story)
    return out_path

if __name__=="__main__":
    print("mlkit OK  autograd:",HAS_AUTOGRAD)

# ============================================================================
# Spectral (Fourier) Neural Operator core — real-arithmetic DFT formulation.
# Learns channel-mixing weights on the lowest `modes` Fourier coefficients.
# Fully autograd-differentiable (no complex FFT), CPU-fast, reproducible.
# ============================================================================
def dft_matrices(N, modes, L=1.0):
    x = np.linspace(0, L, N, endpoint=False)
    k = np.arange(modes)
    theta = 2*np.pi*np.outer(k, x)/L          # (modes, N)
    Fcos = np.cos(theta); Fsin = np.sin(theta)
    # inverse (reconstruction) uses same basis scaled
    return Fcos, Fsin

def init_spectral_operator(N, modes, width, n_layers, seed=0):
    rng=np.random.RandomState(seed)
    P={}
    P["lift"]=(rng.randn(2,width)*0.5, np.zeros(width))   # input: [u, x]
    P["layers"]=[]
    for _ in range(n_layers):
        s=1.0/np.sqrt(width)
        Rc=rng.randn(modes,width,width)*s      # per-mode cos weights
        Rs=rng.randn(modes,width,width)*s      # per-mode sin weights
        Wl=rng.randn(width,width)*s            # local (pointwise) linear
        bl=np.zeros(width)
        P["layers"].append([Rc,Rs,Wl,bl])
    P["proj1"]=(rng.randn(width,width)*np.sqrt(1.0/width), np.zeros(width))
    P["proj2"]=(rng.randn(width,1)*np.sqrt(1.0/width), np.zeros(1))
    return P

def spectral_forward(P, u, grid, Fcos, Fsin, N, act=None):
    """u:(B,N) field, grid:(N,) coords. Returns (B,N) output field."""
    if act is None: act=anp.tanh
    B=u.shape[0]
    g=anp.broadcast_to(grid,(B,N))
    h=anp.stack([u,g],axis=-1)                       # (B,N,2)
    Wl,bl=P["lift"]; h=anp.dot(h,Wl)+bl               # (B,N,width)
    for (Rc,Rs,Wlin,blin) in P["layers"]:
        # spectral part: coeffs a_k=Fcos@h, b_k=Fsin@h  -> (B,modes,width)
        a=anp.einsum("kn,bnc->bkc",Fcos,h)*(2.0/N)
        b=anp.einsum("kn,bnc->bkc",Fsin,h)*(2.0/N)
        a2=anp.einsum("bkc,kcd->bkd",a,Rc)
        b2=anp.einsum("bkc,kcd->bkd",b,Rs)
        spec=anp.einsum("bkd,kn->bnd",a2,Fcos)+anp.einsum("bkd,kn->bnd",b2,Fsin)
        loc=anp.dot(h,Wlin)+blin
        h=act(spec+loc)
    Wp,bp=P["proj1"]; h=act(anp.dot(h,Wp)+bp)
    Wo,bo=P["proj2"]; out=anp.dot(h,Wo)+bo            # (B,N,1)
    return out[...,0]

def spectral_flat(P):
    parts=[P["lift"][0].ravel(),P["lift"][1].ravel()]
    for L in P["layers"]:
        for arr in L: parts.append(np.asarray(arr).ravel())
    parts+=[P["proj1"][0].ravel(),P["proj1"][1].ravel(),
            P["proj2"][0].ravel(),P["proj2"][1].ravel()]
    return np.concatenate(parts)

# ---- generic 1D PDE solvers (finite difference / spectral) ----
def burgers_step(u, dx, dt, nu):
    """One explicit step of viscous Burgers (conservative flux + central diffusion)."""
    f=0.5*u**2
    dfdx=(np.roll(f,-1)-np.roll(f,1))/(2*dx)
    d2u=(np.roll(u,-1)-2*u+np.roll(u,1))/dx**2
    return u+dt*(-dfdx+nu*d2u)

def solve_burgers(u0, dx, dt, nsteps, nu, sub=1):
    u=u0.copy(); traj=[u.copy()]
    for n in range(nsteps):
        for _ in range(sub):
            u=burgers_step(u,dx,dt/sub,nu)
        traj.append(u.copy())
    return np.array(traj)

def heat_step(u, dx, dt, alpha):
    d2u=(np.roll(u,-1)-2*u+np.roll(u,1))/dx**2
    return u+dt*alpha*d2u

# ---- generic Adam that works on ANY nested param structure (dict/list/tuple) ----
def adam_train_any(loss_fn, params, steps=1000, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8,
                   log_every=0):
    from autograd.misc.flatten import flatten
    g=grad(loss_fn)
    x,unflat=flatten(params)
    m=np.zeros_like(x); v=np.zeros_like(x); hist=[]
    for t in range(1,steps+1):
        gx,_=flatten(g(unflat(x)))
        m=b1*m+(1-b1)*gx; v=b2*v+(1-b2)*gx**2
        mh=m/(1-b1**t); vh=v/(1-b2**t)
        x=x-lr*mh/(np.sqrt(vh)+eps)
        if t==1 or t%max(1,steps//200)==0:
            hist.append(float(loss_fn(unflat(x))))
        if log_every and (t%log_every==0 or t==1):
            print(f"  step {t:5d}  loss {hist[-1]:.6e}")
    return unflat(x), hist

# ---- resumable Adam: accumulate training across separate process invocations ----
def resume_adam(loss_fn, params_template, ckpt, chunk=200, lr=4e-3,
                b1=0.9, b2=0.999, eps=1e-8, eval_every=6):
    """Load optimizer state from ckpt (npz) if present, run `chunk` more Adam steps,
    save state back. Returns (params, full_history, total_steps)."""
    from autograd.misc.flatten import flatten
    x, unflat = flatten(params_template)
    if os.path.exists(ckpt):
        d=np.load(ckpt); x=d["x"].copy(); m=d["m"].copy(); v=d["v"].copy()
        t0=int(d["t"]); hist=list(d["hist"])
    else:
        m=np.zeros_like(x); v=np.zeros_like(x); t0=0; hist=[]
    g=grad(loss_fn)
    for i in range(chunk):
        t=t0+i+1
        gx,_=flatten(g(unflat(x)))
        m=b1*m+(1-b1)*gx; v=b2*v+(1-b2)*gx**2
        x=x-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
        if t%eval_every==0: hist.append(float(loss_fn(unflat(x))))
    np.savez(ckpt, x=x, m=m, v=v, t=t0+chunk, hist=np.array(hist))
    return unflat(x), hist, t0+chunk

# ============================================================================
# Multi-channel spectral (Fourier) neural operator: input (B,N,c_in)->(B,N,c_out).
# Used for field->field maps (wave state, Euler shock-tube, Darcy flow).
# ============================================================================
def init_spectral_operator_mc(N, modes, width, n_layers, c_in, c_out, seed=0):
    rng=np.random.RandomState(seed); P={}
    P["lift"]=(rng.randn(c_in,width)*0.5, np.zeros(width)); P["layers"]=[]
    for _ in range(n_layers):
        s=1.0/np.sqrt(width)
        P["layers"].append([rng.randn(modes,width,width)*s, rng.randn(modes,width,width)*s,
                            rng.randn(width,width)*s, np.zeros(width)])
    P["proj1"]=(rng.randn(width,width)*np.sqrt(1.0/width), np.zeros(width))
    P["proj2"]=(rng.randn(width,c_out)*np.sqrt(1.0/width), np.zeros(c_out))
    return P

def spectral_forward_mc(P, inp, Fcos, Fsin, N, act=None):
    if act is None: act=anp.tanh
    Wl,bl=P["lift"]; h=anp.dot(inp,Wl)+bl
    for (Rc,Rs,Wlin,blin) in P["layers"]:
        a=anp.einsum("kn,bnc->bkc",Fcos,h)*(2.0/N)
        b=anp.einsum("kn,bnc->bkc",Fsin,h)*(2.0/N)
        a2=anp.einsum("bkc,kcd->bkd",a,Rc); b2=anp.einsum("bkc,kcd->bkd",b,Rs)
        spec=anp.einsum("bkd,kn->bnd",a2,Fcos)+anp.einsum("bkd,kn->bnd",b2,Fsin)
        h=act(spec+anp.dot(h,Wlin)+blin)
    Wp,bp=P["proj1"]; h=act(anp.dot(h,Wp)+bp)
    Wo,bo=P["proj2"]; return anp.dot(h,Wo)+bo      # (B,N,c_out)
