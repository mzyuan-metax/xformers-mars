# Unified xformers verification suite (runs in any venv; produces per-case artifacts)
# Usage: python verify_xformers.py --outdir <dir>
# Cases cover the vendor-wheel module surface: fmha (flash-delegated), CPU native
# ops, triton kernels, swiglu, import surface, op registration surface.
import argparse, hashlib, json, os, sys, traceback
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", required=True)
args = ap.parse_args()
OUT = args.outdir
os.makedirs(OUT, exist_ok=True)

report = {"cases": {}, "env": {}}
report["env"]["torch"] = torch.__version__
report["env"]["python"] = sys.version.split()[0]
try:
    import xformers
    report["env"]["xformers"] = xformers.__version__
    from xformers import _cpp_lib
    report["env"]["cpp_lib_load_exception"] = repr(_cpp_lib._cpp_library_load_exception)
    report["env"]["built_with_cuda"] = _cpp_lib._built_with_cuda
except Exception as e:
    report["env"]["xformers_import"] = f"{type(e).__name__}: {e}"
    print(json.dumps(report, indent=1))
    sys.exit(1)
report["env"]["cuda_available"] = torch.cuda.is_available()
if torch.cuda.is_available():
    report["env"]["device"] = torch.cuda.get_device_name(0)
    report["env"]["capability"] = list(torch.cuda.get_device_capability(0))

def save_case(name, fn):
    """Run fn(); record status/exception; save tensor outputs as .npy + sha256."""
    rec = {"status": None, "error": None, "metrics": {}, "outputs": {}}
    try:
        res = fn()
        rec["status"] = "OK"
        if isinstance(res, dict):
            for k, v in res.items():
                if torch.is_tensor(v):
                    t = v.detach().contiguous().cpu()
                    # numpy has no bfloat16: store bf16 tensors as float32 copies
                    stored_dtype = t.dtype
                    if t.dtype == torch.bfloat16:
                        t = t.float()
                    fn_path = os.path.join(OUT, f"{name}__{k}.npy")
                    np.save(fn_path, t.numpy())
                    raw = t.numpy().tobytes()
                    rec["outputs"][k] = {
                        "shape": list(t.shape), "dtype": str(stored_dtype),
                        "stored_as": str(t.dtype),
                        "sha256": hashlib.sha256(raw).hexdigest()[:32],
                        "file": os.path.basename(fn_path),
                    }
                elif isinstance(v, (int, float, str, bool, type(None))):
                    rec["metrics"][k] = v
                else:
                    rec["metrics"][k] = str(v)
        elif torch.is_tensor(res):
            t = res.detach().contiguous().cpu()
            stored_dtype = t.dtype
            if t.dtype == torch.bfloat16:
                t = t.float()
            fn_path = os.path.join(OUT, f"{name}__out.npy")
            np.save(fn_path, t.numpy())
            rec["outputs"]["out"] = {
                "shape": list(t.shape), "dtype": str(stored_dtype),
                "stored_as": str(t.dtype),
                "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()[:32],
                "file": os.path.basename(fn_path),
            }
    except Exception as e:
        rec["status"] = "FAIL"
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        tb = traceback.format_exc().splitlines()[-3:]
        rec["error_tail"] = " | ".join(x.strip() for x in tb)
    report["cases"][name] = rec
    print(f"[{rec['status']}] {name}" + (f" :: {rec['error']}" if rec["error"] else ""), flush=True)
    return rec

torch.manual_seed(1234)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- import surface ----------
for mod in ["xformers.ops", "xformers.ops.fmha", "xformers.triton", "xformers.sparse",
            "xformers.components", "xformers.factory", "xformers.profiler",
            "xformers.checkpoint", "xformers.helpers"]:
    def _imp(mod=mod):
        __import__(mod)
        return {"imported": mod}
    save_case(f"import__{mod.replace('.', '_')}", _imp)

# ---------- op registration surface ----------
def _op_surface():
    from xformers.ops import common
    names = ["efficient_attention_forward_cutlass", "efficient_attention_backward_cutlass",
             "efficient_attention_forward_small_k", "efficient_attention_backward_small_k",
             "efficient_attention_forward_decoder", "matmul_with_mask",
             "sddmm_sputnik", "spmm_sputnik", "sparse_softmax_sputnik",
             "sparse_softmax_backward_sputnik", "index_select", "scaled_index_addF",
             "scaled_index_addB", "swiglu_packedw", "dual_gemm_silu_identity_mul",
             "silu_bw_fused", "gemm_fused_operand_sum", "_temp_dropout",
             "_cutlass_rand_uniform"]
    out = {}
    for n in names:
        try:
            op = getattr(torch.ops.xformers, n)
            out[n] = "present"
        except Exception:
            out[n] = "absent"
    # xformers_flash library (registered by flash.py when flash_attn importable)
    try:
        getattr(torch.ops.xformers_flash, "flash_fwd")
        out["xformers_flash::flash_fwd"] = "present"
        getattr(torch.ops.xformers_flash, "flash_bwd")
        out["xformers_flash::flash_bwd"] = "present"
    except Exception:
        out["xformers_flash"] = "absent"
    return out
save_case("op_surface", _op_surface)

# ---------- FMHA: memory_efficient_attention vs SDPA ----------
from xformers.ops import memory_efficient_attention, LowerTriangularMask

def sdpa_ref(q, k, v, causal=False):
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if causal:
        S = q.shape[1]
        mask = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        out = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt)
    return out.transpose(1, 2)

for dtype in (torch.float16, torch.bfloat16, torch.float32):
    q = torch.randn((2, 128, 8, 64), dtype=dtype, device=dev)
    k = torch.randn((2, 128, 8, 64), dtype=dtype, device=dev)
    v = torch.randn((2, 128, 8, 64), dtype=dtype, device=dev)

    def _fwd(q=q, k=k, v=v, dtype=dtype):
        out = memory_efficient_attention(q, k, v)
        ref = sdpa_ref(q, k, v)
        md = (out.float() - ref.float()).abs().max().item()
        return {"out": out, "max_abs_diff_vs_sdpa": md}
    save_case(f"mea_fwd_{dtype}", _fwd)

    def _causal(q=q, k=k, v=v, dtype=dtype):
        out = memory_efficient_attention(q, k, v, attn_bias=LowerTriangularMask())
        ref = sdpa_ref(q, k, v, causal=True)
        md = (out.float() - ref.float()).abs().max().item()
        return {"out": out, "max_abs_diff_vs_sdpa_causal": md}
    save_case(f"mea_causal_{dtype}", _causal)

    qr = q.clone().requires_grad_(True)
    kr = k.clone().requires_grad_(True)
    vr = v.clone().requires_grad_(True)
    def _bwd(qr=qr, kr=kr, vr=vr, dtype=dtype):
        out = memory_efficient_attention(qr, kr, vr)
        out.sum().backward()
        return {"out": out, "qgrad": qr.grad, "kgrad": kr.grad, "vgrad": vr.grad,
                "qgrad_finite": bool(torch.isfinite(qr.grad).all())}
    save_case(f"mea_bwd_{dtype}", _bwd)

# GQA / MQA shape check (flash supports different value embed? keep standard MHA only)
# 3D input (no batch)
def _mea_3d():
    q = torch.randn((128, 8, 64), dtype=torch.float16, device=dev)
    k = torch.randn((128, 8, 64), dtype=torch.float16, device=dev)
    v = torch.randn((128, 8, 64), dtype=torch.float16, device=dev)
    out = memory_efficient_attention(q, k, v)
    return {"out": out}
save_case("mea_3d_fp16", _mea_3d)

# explicit cutlass op (expected FAIL: no CUDA impl in vendor blueprint)
def _cutlass_direct():
    from xformers.ops.fmha import cutlass
    q = torch.randn((2, 128, 8, 64), dtype=torch.float16, device=dev)
    k = torch.randn((2, 128, 8, 64), dtype=torch.float16, device=dev)
    v = torch.randn((2, 128, 8, 64), dtype=torch.float16, device=dev)
    from xformers.ops.fmha.common import Inputs
    inp = Inputs(query=q, key=k, value=v, p=0.0, attn_bias=None, scale=None)
    out, ctx = cutlass.FwOp.apply(inp, False)
    return {"out": out}
save_case("cutlass_fwop_direct_fp16", _cutlass_direct)

# ---------- masked_matmul ----------
from xformers.ops import masked_matmul
for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
    a = torch.randn((4, 8, 16), device=device)
    b = torch.randn((4, 16, 12), device=device)
    mbool = torch.zeros((4, 8, 12), dtype=torch.bool, device=device)
    mbool[:, :, 5:] = True
    def _mm_bool(a=a, b=b, mbool=mbool, device=device):
        out = masked_matmul(a, b, mbool)
        ref = (a @ b).masked_fill(~mbool, float("-inf"))
        md = (out - ref).abs()[torch.isfinite(ref)].max().item() if torch.isfinite(ref).any() else 0.0
        neg_ok = bool(torch.isinf(out[~mbool & (out != 0)]).all()) if (~mbool).any() else True
        return {"out": out, "max_abs_diff": md, "masked_is_neg_inf": neg_ok}
    save_case(f"masked_matmul_bool_{device}", _mm_bool)
    madd = torch.randn((4, 8, 12), device=device) * 0.1
    def _mm_add(a=a, b=b, madd=madd, device=device):
        out = masked_matmul(a, b, madd)
        ref = a @ b + madd
        return {"out": out, "max_abs_diff": (out - ref).abs().max().item()}
    save_case(f"masked_matmul_add_{device}", _mm_add)

# ---------- sputnik CPU ops ----------
ri = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
ro = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
ci = torch.tensor([2, 0, 1, 2], dtype=torch.int32)
a3 = torch.randn((2, 3, 4))
b3 = torch.randn((2, 4, 4))
vals3 = torch.randn((2, 4))

def _sddmm():
    out = torch.ops.xformers.sddmm_sputnik(a3, b3, ri, ro, ci)
    row_of_j = []
    for j in range(ci.shape[0]):
        for i in range(len(ro) - 1):
            if ro[i] <= j < ro[i + 1]:
                row_of_j.append(i)
    ref = torch.zeros((2, ci.shape[0]))
    for bb in range(2):
        for j in range(ci.shape[0]):
            ref[bb, j] = (a3[bb, row_of_j[j]] * b3[bb, ci[j].item()]).sum()
    return {"out": out, "max_abs_diff": (out - ref).abs().max().item()}
save_case("sddmm_sputnik_cpu", _sddmm)

def _spmm():
    out = torch.ops.xformers.spmm_sputnik(b3, ri, vals3, ro, ci, 3)
    ref = torch.zeros((2, 3, b3.shape[2]))
    for bb in range(2):
        for i in range(3):
            for l in range(ro[i].item(), ro[i + 1].item()):
                ref[bb, i] += vals3[bb, l] * b3[bb, ci[l].item()]
    return {"out": out, "max_abs_diff": (out - ref).abs().max().item()}
save_case("spmm_sputnik_cpu", _spmm)

def _sparse_softmax():
    out = torch.ops.xformers.sparse_softmax_sputnik(3, 4, ri, vals3, ro, ci)
    ok_rows = True
    for bb in range(2):
        for i in range(3):
            seg = out[bb, ro[i].item():ro[i + 1].item()]
            if seg.numel() > 0 and abs(seg.sum().item() - 1.0) > 1e-4:
                ok_rows = False
    # reference: per-row softmax over the CSR row segment
    ref = torch.zeros_like(out)
    for bb in range(2):
        for i in range(3):
            s, e = ro[i].item(), ro[i + 1].item()
            if e > s:
                seg = vals3[bb, s:e]
                ref[bb, s:e] = torch.softmax(seg, dim=0)
    return {"out": out, "rowsum_ok": ok_rows, "max_abs_diff": (out - ref).abs().max().item()}
save_case("sparse_softmax_sputnik_cpu", _sparse_softmax)

def _sparse_softmax_bwd():
    # schema: (int m, int n, row_indices, values, gradient, row_offsets, column_indices)
    grad = torch.randn((2, 4))
    vals = torch.randn((2, 4))
    out = torch.ops.xformers.sparse_softmax_backward_sputnik(3, 4, ri, vals, grad, ro, ci)
    return {"out": out}
save_case("sparse_softmax_bwd_sputnik_cpu", _sparse_softmax_bwd)

# ---------- swiglu ----------
from xformers.ops import SwiGLU, swiglu
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        def _sw(dtype=dtype, device=device):
            torch.manual_seed(7)
            mod = SwiGLU(64, 128, 32).to(device=device, dtype=dtype)
            x = torch.randn((8, 64), dtype=dtype, device=device)
            out = mod(x)
            # reference: eager decomposition (same weights; w12 packs [w1; w2] on dim 0)
            import torch.nn.functional as F
            w1, w2 = mod.w12.weight.chunk(2, dim=0)
            b1, b2 = mod.w12.bias.chunk(2, dim=0)
            ref = F.linear(F.silu(F.linear(x, w1, b1)) * F.linear(x, w2, b2), mod.w3.weight, mod.w3.bias)
            md = (out.float() - ref.float()).abs().max().item()
            return {"out": out, "max_abs_diff_vs_eager": md}
        save_case(f"swiglu_{dtype}_{device}", _sw)

# ---------- triton kernels ----------
def _t_softmax():
    from xformers.triton.softmax import softmax as ts
    x = torch.randn((4, 100), dtype=torch.float16, device=dev)
    out = ts(x)
    ref = torch.softmax(x.float(), dim=-1)
    return {"out": out, "max_abs_diff": (out.float() - ref).abs().max().item()}
save_case("triton_softmax_fp16", _t_softmax)

def _t_layernorm():
    from xformers.triton.layer_norm import layer_norm as tln
    x = torch.randn((4, 64), dtype=torch.float16, device=dev)
    w = torch.ones((64,), dtype=torch.float16, device=dev)
    b = torch.zeros((64,), dtype=torch.float16, device=dev)
    out = tln(x, w, b, 1e-5)
    ref = torch.nn.functional.layer_norm(x.float(), (64,), w.float(), b.float(), 1e-5)
    return {"out": out, "max_abs_diff": (out.float() - ref).abs().max().item()}
save_case("triton_layernorm_fp16", _t_layernorm)

def _t_rmsnorm():
    from xformers.ops import RMSNorm
    torch.manual_seed(3)
    with torch.no_grad():
        m = RMSNorm(64).to(dev)
        x = torch.randn((4, 10, 64), dtype=torch.float16, device=dev)
        out = m(x)
        xf = x.float()
        ref = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6) * m.weight.float()
        return {"out": out, "max_abs_diff": (out.float() - ref).abs().max().item()}
save_case("triton_rmsnorm_fp16", _t_rmsnorm)

def _t_dropout():
    from xformers.triton.dropout import dropout as tdrop
    torch.manual_seed(11)
    x = torch.randn((4, 64), dtype=torch.float16, device=dev)
    out = tdrop(x, 0.5)
    return {"out": out, "dropout_rate_check": float((out == 0).float().mean())}
save_case("triton_dropout_fp16", _t_dropout)

# ---------- components (post-guard) ----------
def _components_act():
    from xformers.components.activations import build_activation, Activation
    act = build_activation(Activation.GeLU)
    x = torch.randn((4, 8), device=dev)
    return {"out": act(x)}
save_case("components_activation", _components_act)

def _components_mlp():
    from xformers.components.feedforward import MLP
    from xformers.components.activations import Activation
    m = MLP(dim_model=64, dropout=0.0, activation=Activation.GeLU,
            hidden_layer_multiplier=2).to(dev)
    x = torch.randn((4, 64), device=dev)
    return {"out": m(x)}
save_case("components_mlp", _components_mlp)

# ---------- summary ----------
nok = sum(1 for r in report["cases"].values() if r["status"] == "OK")
nfail = sum(1 for r in report["cases"].values() if r["status"] == "FAIL")
report["summary"] = {"total": len(report["cases"]), "ok": nok, "fail": nfail}
with open(os.path.join(OUT, "report.json"), "w") as f:
    json.dump(report, f, indent=1, default=str)
print(f"SUMMARY total={len(report['cases'])} ok={nok} fail={nfail}")
print("VERIFY_DONE")