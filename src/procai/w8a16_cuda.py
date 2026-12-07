"""W8A16 fused CUDA GEMM for ProcAI decode/verify (M=1..8).

y[M,N] = x[M,K] @ dequant(qweight[N,K], scales[N,K//64]).T + bias[N]

Weight format is data/attic/w4a16/quant8.py EXACTLY (group-64 symmetric int8,
qweight [N,K] row-major int8, scales [N,K//64]) except scales are bf16
(the handoff's accepted W8A16 quality numbers used bf16 scales: 186 -> ~100 MB).

Why CUDA C++ and not Triton: the Triton W8A16 GEMV lost 3.5x to cuBLAS
(35.6 vs 10.8 us, scalar VRAM access patterns). This kernel does one
coalesced 128B/warp pass over int8 weights + bf16 scales, no temp, and must
beat F.linear on bytes (1.7 vs 3.3 MB at gates shape) - the microbench in
/tmp/opencode/w8cuda/bench_kernel.py decides, not this docstring.

Design (sm_86, 46 SMs):
  grid (cdiv(N,WARPS_PER_BLOCK), M), WARPS_PER_BLOCK in {4,8}.
  Each block loads its x row once into __shared__ float s_x[K] (max live
  K=2560 -> 10 KB). Each warp owns 1 output row. K%128==0: each thread
  reads int32 (4 int8; 128B/warp fully coalesced = 2 groups of 64,
  lane<16 first scale, lane>=16 second). K%64==0 fallback: int16
  (1 group/warp). fp32 accumulate, __shfl_down_sync reduce, +bias, store.
M range: the kernel itself takes any M (grid.y), but traffic scales with M
(each m-block re-reads the weights), so w8a16_linear routes M>8 to
dequant+F.linear (prefill/batched path - a DESIGNED path, LOUD once).
Larger M wants weight reuse across rows (cuBLAS with a dequantized temp),
not a per-row GEMV.

Graph/compile safety: the op is @torch.library.custom_op (opaque to
dynamo -> fullgraph OK), one kernel launch, no RNG, no input allocs,
static shapes (output alloc is a static captured pool alloc) -> CUDAGraph
safe after one warmup per (N,K). Both are TESTED in bench_kernel.py.

Importing this module never touches CUDA or nvcc: the extension builds
lazily on first CUDA call (load_inline, auto-cached .so under
$TORCH_EXTENSIONS_DIR/procai_w8a16/).
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "GROUP", "QMAX", "HAS_CUDA", "quantize_linear_weight8", "dequant_weight8",
    "w8a16_linear", "w8a16_gemv_op", "W8A16Linear", "inject_w8a16",
]

GROUP = 64
QMAX = 127.0
HAS_CUDA = torch.cuda.is_available()

_LOUD_ONCE = set()


def _loud_once(key, msg):
    if key not in _LOUD_ONCE:
        _LOUD_ONCE.add(key)
        print(f"W8A16 LOUD: {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# format (quant8.py mirror, bf16 scales)
# --------------------------------------------------------------------------

@torch.no_grad()
def quantize_linear_weight8(W, group=GROUP):
    """W [out,in] fp -> (int8 q [out,in] row-major, bf16 scales [out,in//64]).

    Group-64 symmetric (no zero-point), device-preserving (CPU or CUDA).
    """
    assert W.dim() == 2 and W.shape[1] % group == 0, f"bad shape {tuple(W.shape)}"
    Wf = W.detach().to(torch.float32)
    out, inf = Wf.shape
    ng = inf // group
    g = Wf.view(out, ng, group)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = (amax / QMAX).clamp_min(1e-12)
    q = (g / scale).round().clamp(-128, 127).to(torch.int8)
    return q.view(out, inf).contiguous(), scale.squeeze(-1).to(torch.bfloat16).contiguous()


def dequant_weight8(q, scales, group=GROUP, dtype=torch.float32):
    """Full fp reconstruction [out,in] (reference / prefill path)."""
    out, ng = scales.shape
    return (q.view(out, ng, group).to(torch.float32)
            * scales.to(torch.float32).unsqueeze(-1)).view(out, -1).to(dtype)


# --------------------------------------------------------------------------
# CUDA kernel (built lazily)
# --------------------------------------------------------------------------

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

template <typename OutT, typename BiasT, int WPB, bool HAS_BIAS, bool K128>
__global__ void w8a16_kernel(
    const OutT* __restrict__ x,        // [M,K]
    const int8_t* __restrict__ q,      // [N,K] row-major
    const __nv_bfloat16* __restrict__ s,  // [N,NG]
    const BiasT* __restrict__ bias,    // [N] or nullptr
    OutT* __restrict__ y,              // [M,N]
    int N, int K, int NG) {
  extern __shared__ float s_x[];  // [K]
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * WPB + warp;

  // one cooperative load of x[m] per block, then __syncthreads (all threads
  // participate: the n>=N early-out is AFTER the barrier, and lanes of a
  // warp share one n so the warp never diverges at the shuffle reduce).
  const OutT* xr = x + (int64_t)m * K;
  for (int i = tid; i < K; i += blockDim.x) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) s_x[i] = __bfloat162float(xr[i]);
    else s_x[i] = xr[i];
  }
  __syncthreads();
  if (n >= N) return;

  const int8_t* qr = q + (int64_t)n * K;
  const __nv_bfloat16* sr = s + (int64_t)n * NG;
  float acc = 0.f;
  if constexpr (K128) {
    // 128 int8/warp/chunk, fully coalesced; 2 groups of 64 per chunk.
    const int chunks = K >> 7;
    for (int c = 0; c < chunks; ++c) {
      const float sc = __bfloat162float(sr[(c << 1) + (lane >> 4)]);
      const int32_t packed = reinterpret_cast<const int32_t*>(qr + (c << 7))[lane];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = (float)((int8_t)(packed >> (j << 3))) * sc;
        acc += w * s_x[(c << 7) + (lane << 2) + j];
      }
    }
  } else {
    // K%64==0 general branch: 64 int8/warp/chunk, 1 group per chunk.
    const int chunks = K >> 6;
    for (int c = 0; c < chunks; ++c) {
      const float sc = __bfloat162float(sr[c]);
      const int16_t packed = reinterpret_cast<const int16_t*>(qr + (c << 6))[lane];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float w = (float)((int8_t)(packed >> (j << 3))) * sc;
        acc += w * s_x[(c << 6) + (lane << 1) + j];
      }
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    float v = acc;
    if constexpr (HAS_BIAS) {
      if constexpr (std::is_same_v<BiasT, __nv_bfloat16>) v += __bfloat162float(bias[n]);
      else v += bias[n];
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) y[(int64_t)m * N + n] = __float2bfloat16_rn(v);
    else y[(int64_t)m * N + n] = v;
  }
}

template <typename OutT, typename BiasT, int WPB, bool HAS_BIAS, bool K128>
static void launch_typed(
    const OutT* x, const int8_t* q, const __nv_bfloat16* s,
    const BiasT* bias, OutT* y, int M, int N, int K, int NG,
    cudaStream_t stream) {
  dim3 grid((N + WPB - 1) / WPB, M);
  dim3 block(WPB * 32);
  size_t shmem = (size_t)K * sizeof(float);
  w8a16_kernel<OutT, BiasT, WPB, HAS_BIAS, K128>
      <<<grid, block, shmem, stream>>>(x, q, s, bias, y, N, K, NG);
}

static void w8a16_gemv_impl(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                            torch::Tensor bias, bool has_bias, torch::Tensor y,
                            int64_t wpb) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && s.is_cuda() && y.is_cuda(),
              "w8a16: all tensors must be CUDA");
  TORCH_CHECK(x.dim() == 2 && q.dim() == 2 && s.dim() == 2 && y.dim() == 2,
              "w8a16: want 2D x[M,K] q[N,K] s[N,NG] y[M,N]");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(0);
  TORCH_CHECK(q.size(1) == K, "w8a16: K mismatch x vs qweight");
  TORCH_CHECK(K % 64 == 0, "w8a16: group-64 needs K % 64 == 0, got K=", K);
  const int NG = K / 64;
  TORCH_CHECK(s.size(0) == N && s.size(1) == NG, "w8a16: want scales [N,NG]");
  TORCH_CHECK(y.size(0) == M && y.size(1) == N, "w8a16: bad out shape");
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && s.is_contiguous() &&
                  y.is_contiguous(),
              "w8a16: contiguous inputs only (call .contiguous() first)");
  TORCH_CHECK(q.dtype() == torch::kInt8, "w8a16: qweight must be int8");
  TORCH_CHECK(s.dtype() == torch::kBFloat16, "w8a16: scales must be bf16");
  TORCH_CHECK(x.dtype() == y.dtype() &&
                  (x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32),
              "w8a16: x/y must both be bf16 or both fp32");
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.dim() == 1 && bias.size(0) == N &&
                    bias.is_contiguous(),
                "w8a16: bias must be contiguous CUDA [N]");
    TORCH_CHECK(bias.dtype() == torch::kFloat32 || bias.dtype() == torch::kBFloat16,
                "w8a16: bias must be fp32 or bf16");
  }
  TORCH_CHECK(wpb == 4 || wpb == 8, "w8a16: wpb must be 4 or 8");
  TORCH_CHECK((int64_t)K * 4 <= 49152, "w8a16: K too large for shared");
  const bool k128 = (K % 128 == 0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int8_t* qp = q.data_ptr<int8_t>();
  const __nv_bfloat16* sp =
      reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>());

#define W8A16_LAUNCH(OT, CT, BT, CBT, HB)                                      \
  {                                                                             \
    const OT* xp = reinterpret_cast<const OT*>(x.data_ptr<CT>());               \
    OT* yp = reinterpret_cast<OT*>(y.data_ptr<CT>());                           \
    const BT* bp = nullptr;                                                     \
    if constexpr (HB)                                                           \
      bp = reinterpret_cast<const BT*>(bias.data_ptr<CBT>());                   \
    if (wpb == 4) {                                                             \
      if (k128)                                                                 \
        launch_typed<OT, BT, 4, HB, true>(xp, qp, sp, bp, yp, M, N, K, NG,       \
                                          stream);                              \
      else                                                                      \
        launch_typed<OT, BT, 4, HB, false>(xp, qp, sp, bp, yp, M, N, K, NG,      \
                                           stream);                             \
    } else {                                                                    \
      if (k128)                                                                 \
        launch_typed<OT, BT, 8, HB, true>(xp, qp, sp, bp, yp, M, N, K, NG,       \
                                          stream);                              \
      else                                                                      \
        launch_typed<OT, BT, 8, HB, false>(xp, qp, sp, bp, yp, M, N, K, NG,      \
                                           stream);                             \
    }                                                                           \
  }

  if (x.dtype() == torch::kBFloat16) {
    if (!has_bias) {
      W8A16_LAUNCH(__nv_bfloat16, at::BFloat16, float, float, false);
    } else if (bias.dtype() == torch::kFloat32) {
      W8A16_LAUNCH(__nv_bfloat16, at::BFloat16, float, float, true);
    } else {
      W8A16_LAUNCH(__nv_bfloat16, at::BFloat16, __nv_bfloat16, at::BFloat16, true);
    }
  } else {
    if (!has_bias) {
      W8A16_LAUNCH(float, float, float, float, false);
    } else if (bias.dtype() == torch::kFloat32) {
      W8A16_LAUNCH(float, float, float, float, true);
    } else {
      W8A16_LAUNCH(float, float, __nv_bfloat16, at::BFloat16, true);
    }
  }
#undef W8A16_LAUNCH
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "w8a16: kernel launch failed");
}

void w8a16_gemv_launch(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                       torch::Tensor bias, torch::Tensor y, int64_t wpb) {
  w8a16_gemv_impl(x, q, s, bias, true, y, wpb);
}

void w8a16_gemv_launch_nobias(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                              torch::Tensor y, int64_t wpb) {
  w8a16_gemv_impl(x, q, s, torch::Tensor(), false, y, wpb);
}
"""

_CPP_SRC = r"""
#include <torch/types.h>
void w8a16_gemv_launch(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                       torch::Tensor bias, torch::Tensor y, int64_t wpb);
void w8a16_gemv_launch_nobias(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                              torch::Tensor y, int64_t wpb);
"""

_MOD = None
_BUILD_ERR = None

# warps-per-block rule (bench_kernel.py measures 4 vs 8 per shape; this default
# is overwritten only with measured numbers - see data/attic/w8cuda_report.md).
_WPB_OVERRIDE = None


def _wpb_for(N):
    if _WPB_OVERRIDE is not None:
        return _WPB_OVERRIDE
    return 8 if N >= 1024 else 4


def _ensure_built():
    """Build (once, cached .so) and return the extension module. Raises loudly."""
    global _MOD, _BUILD_ERR
    if _MOD is not None:
        return _MOD
    if _BUILD_ERR is not None:
        raise RuntimeError(f"w8a16 build failed (cached): {_BUILD_ERR}")
    if not torch.cuda.is_available():
        raise RuntimeError("w8a16 kernel needs CUDA")
    if "CUDA_HOME" not in os.environ and os.path.isdir("/opt/cuda"):
        os.environ["CUDA_HOME"] = "/opt/cuda"
    # single-arch build: fast (~1 min cold, no-op cached), sm_86 = 3070 Laptop.
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    try:
        from torch.utils.cpp_extension import load_inline
        _MOD = load_inline(
            name="procai_w8a16",
            cpp_sources=[_CPP_SRC],
            cuda_sources=[_CUDA_SRC],
            functions=["w8a16_gemv_launch", "w8a16_gemv_launch_nobias"],
            extra_cuda_cflags=["-O3", "-gencode", "arch=compute_86,code=sm_86"],
            verbose=False,
        )
    except Exception as e:
        _BUILD_ERR = f"{type(e).__name__}: {e}"
        raise RuntimeError(f"w8a16 build failed: {_BUILD_ERR}") from e
    return _MOD


# --------------------------------------------------------------------------
# custom op + dispatcher
# --------------------------------------------------------------------------

@torch.library.custom_op("procai::w8a16_gemv", mutates_args=())
def w8a16_gemv_op(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
    """Graph-safe fused W8A16 GEMM. x [M,K] -> [M,N]. See module docstring.

    Only executed under torch.compile (inductor calls it as one extern
    kernel launch) and in standalone tests: the eager hot path calls
    _w8a16_raw directly (custom_op redispatch costs ~12 us/call, more than
    the kernel itself at small N - measured, see the report)."""
    return _w8a16_raw(x, qweight, scales, bias)


@w8a16_gemv_op.register_fake
def _w8a16_gemv_fake(x, qweight, scales, bias=None):
    return x.new_empty(x.shape[0], qweight.shape[0])


def _w8a16_raw(x2d, qweight, scales, bias):
    """Direct extension call: one alloc + one launch, ~3 us overhead."""
    mod = _ensure_built()
    out = torch.empty(x2d.shape[0], qweight.shape[0],
                      device=x2d.device, dtype=x2d.dtype)
    if bias is None:
        mod.w8a16_gemv_launch_nobias(x2d, qweight, scales, out,
                                     _wpb_for(qweight.shape[0]))
    else:
        mod.w8a16_gemv_launch(x2d, qweight, scales, bias, out,
                              _wpb_for(qweight.shape[0]))
    return out


# M above which the kernel's per-row weight re-reads lose to one dequant +
# one cuBLAS call (weight bytes read once). Microbench-measured, §4 of the
# report; decode/verify live at M<=4.
M_MAX_KERNEL = 8


def w8a16_linear(x, qweight, scales, bias=None):
    """x [...,K] -> [...,N] through (qweight [N,K], scales [N,NG], bias [N]?).

    M<=8 on CUDA: the fused kernel. Anything else (prefill rows, big
    batches, CPU): dequant+F.linear - a DESIGNED path (weight reuse across
    rows beats per-row GEMV there), LOUD once per process so no silent
    fallback ever hides in a benchmark.
    """
    K = x.shape[-1]
    M = x.numel() // K
    N = qweight.shape[0]
    if (x.is_cuda and 1 <= M <= M_MAX_KERNEL and K % GROUP == 0
            and qweight.dtype == torch.int8 and scales.dtype == torch.bfloat16
            and (bias is None or bias.dtype in (torch.float32, torch.bfloat16))):
        x2d = x if (x.dim() == 2 and x.is_contiguous()) \
            else x.reshape(M, K).contiguous()
        if torch.compiler.is_compiling():
            # dynamo/inductor: opaque singleton -> fullgraph OK, one extern
            # launch per replay, zero python dispatch inside graphs.
            y2d = w8a16_gemv_op(x2d, qweight, scales, bias)
        else:
            # eager + eager CUDAGraph capture: direct call (custom_op
            # redispatch is ~12 us, the kernel is ~6 us - measured).
            y2d = _w8a16_raw(x2d, qweight, scales, bias)
        return y2d if x.dim() == 2 else y2d.reshape(*x.shape[:-1], N)
    if x.is_cuda:
        _loud_once("dequant-cuda",
                   f"dequant+F.linear path on CUDA (M={M}, K={K}): prefill or "
                   f"batch rows share one dequantized weight read - by design, "
                   f"not the M<=8 kernel.")
    else:
        _loud_once("dequant-cpu",
                   "CPU tensors: dequant+F.linear reference (no CUDA kernel).")
    W = dequant_weight8(qweight, scales).to(x.dtype)
    b = bias.to(x.dtype) if bias is not None else None
    return F.linear(x, W, b)


# --------------------------------------------------------------------------
# module + injection (apply_dtype(model, "w8a16") entry point lives here)
# --------------------------------------------------------------------------

class W8A16Linear(nn.Module):
    """Drop-in nn.Linear replacement backed by int8 + bf16 scales.

    forward dispatches exactly like w8a16_linear (kernel at M<=8 on CUDA,
    dequant path otherwise), so prefill/full-forward stay correct while the
    static decode paths get the kernel. Storage dtypes are pinned across
    .to() (device still moves): a dtype cast can never silently corrupt q
    (int8) / scales (bf16) / bias (fp32).
    """

    def __init__(self, lin: nn.Linear):
        super().__init__()
        assert isinstance(lin, nn.Linear) and not isinstance(lin, W8A16Linear)
        assert lin.in_features % GROUP == 0, f"K={lin.in_features} not % 64"
        q, s = quantize_linear_weight8(lin.weight.detach())
        self.register_buffer("qweight", q)
        self.register_buffer("scales", s)
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().to(torch.float32))
        else:
            self.bias = None
        self.out_features, self.in_features = lin.weight.shape

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # pin storage dtypes (device moves preserved; value-preserving for
        # device-only fn - dtype recasts are refused upstream in apply_dtype).
        if self.qweight.dtype != torch.int8:
            self.qweight = self.qweight.to(torch.int8)
            _loud_once("repin", ".to() tried to change W8A16 storage dtype; pinned back.")
        if self.scales.dtype != torch.bfloat16:
            self.scales = self.scales.to(torch.bfloat16)
            _loud_once("repin", ".to() tried to change W8A16 storage dtype; pinned back.")
        if self.bias is not None and self.bias.dtype != torch.float32:
            self.bias = self.bias.to(torch.float32)
            _loud_once("repin", ".to() tried to change W8A16 storage dtype; pinned back.")
        return self

    def forward(self, x):
        return w8a16_linear(x, self.qweight, self.scales, self.bias)


def inject_w8a16(model, verbose=True):
    """Quantize ALL nn.Linear with in%64==0 (incl. untied U, excl. k/v=32
    adapters) + the tied E/U pair in place (uquant verdict: GO).

    Tied models (U is None): E.weight := dequant(Q(E)) in place (stays a
    bf16 Embedding - lookup path untouched) and (q,s) go to model._Uq/_Us
    for the kernel-routed unembed. Returns (model, n_quant, skipped).
    Idempotent (re-inject is a no-op with a note)."""
    if getattr(model, "_w8a16", False):
        if verbose:
            print("w8a16: already injected, no-op", file=sys.stderr)
        return model, 0, []
    model.to(torch.bfloat16)
    n, skipped = 0, []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear) or isinstance(child, W8A16Linear):
                continue
            if child.in_features % GROUP != 0:
                skipped.append(f"{name}.{cname} [{child.out_features},{child.in_features}]")
                continue
            setattr(mod, cname, W8A16Linear(child))
            n += 1
    # tied E/U [12000,640]: quantize in place (uquant: GO, -7.2 MB static).
    if getattr(model, "U", "missing") is None and hasattr(model, "E"):
        with torch.no_grad():
            q, s = quantize_linear_weight8(model.E.weight.detach())
            model.E.weight.copy_(dequant_weight8(q, s).to(model.E.weight.dtype))
            model.register_buffer("_Uq", q)
            model.register_buffer("_Us", s)
            model._U_is_q = True
        n += 1
        what_u = "tied E/U in place"
    else:
        what_u = "untied U via generic loop" if hasattr(model, "U") else "no U attr"
    for m in model.modules():
        if hasattr(m, "_fused_cache"):
            m._fused_cache = None
    model._w8a16 = True
    if verbose:
        print(f"w8a16: quantized {n} linears ({what_u}); "
              f"skipped {len(skipped)}: {skipped}", file=sys.stderr)
    return model, n, skipped
