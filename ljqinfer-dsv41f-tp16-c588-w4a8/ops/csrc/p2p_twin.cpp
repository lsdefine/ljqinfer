// Adjacent-die (rank ^ 1) lock-free MXLink P2P twin join for Decode wo_a.
// Replaces 16-die world mcclAllGather + r3join with a single CUDA-Graph-safe
// one-sided uint4 P2P push + fine-grained per-block flag handshake.
//
// Two independent buckets (B<=5: 4x512, B>5: 8x512) isolate their own
// 4-slot ring buffers, fine-grained flag arrays, and device-side blk_seq[],
// guaranteeing zero slot collision under arbitrary dynamic batch switching.
#include <mc_runtime.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kSlots = 4;
constexpr int kMaxRowsB0 = 32;
constexpr int kMaxRowsB1 = 256;
constexpr int kColsU4 = 256; // 2048 bf16 = 4096 bytes = 256 uint4

struct Bucket {
    int nblk;
    int max_rows;
    int slot_u4;
    uint4* local_data;
    uint4* peer_data;
    uint64_t* local_flags;
    uint64_t* peer_flags;
    uint64_t* blk_seq;
};

struct TwinCtx {
    int rank;
    int peer;
    int is_odd;
    Bucket b[2];
};

__device__ __forceinline__ void st_flag_rel(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

__device__ __forceinline__ uint64_t ld_flag_acq(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

__global__ void k_twin_join_push(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    uint4* __restrict__ peer_data,
    const uint4* __restrict__ local_data,
    uint64_t* __restrict__ peer_flags,
    const uint64_t* __restrict__ local_flags,
    uint64_t* __restrict__ blk_seq,
    int rows,
    int is_odd,
    int nblk,
    int slot_u4) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const int total = rows * kColsU4;
    const int chunk = (total + nblk - 1) / nblk;
    const int beg = bid * chunk;
    const int end = (beg + chunk < total) ? (beg + chunk) : total;

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t s = blk_seq[bid] + 1;
        blk_seq[bid] = s;
        s_seq = s;
    }
    __syncthreads();
    const uint64_t seq = s_seq;
    const int slot = (int)(seq & (kSlots - 1));
    uint4* pd = peer_data + (size_t)slot * slot_u4;
    const uint4* ld = local_data + (size_t)slot * slot_u4;

    const int own_off = is_odd ? kColsU4 : 0;
    const int peer_off = is_odd ? 0 : kColsU4;

    // 1. Push local x -> peer's ring slot AND copy local x -> own half of out.
    for (int i = beg + tid; i < end; i += nthr) {
        uint4 v = x[i];
        pd[i] = v;
        int r = i >> 8;
        int c = i & 255;
        out[(r << 9) + own_off + c] = v;
    }
    __syncthreads();

    // 2. System-scope fence flushes peer_data stores across MXLink before flag.
    if (tid == 0) {
        __threadfence_system();
        st_flag_rel(&peer_flags[slot * nblk + bid], seq);
        const uint64_t* lfp = &local_flags[slot * nblk + bid];
        while (ld_flag_acq(lfp) < seq) {}
        __threadfence_system();
    }
    __syncthreads();

    // 3. Read peer's pushed x from our local ring slot -> peer half of out.
    for (int i = beg + tid; i < end; i += nthr) {
        uint4 v = ld[i];
        int r = i >> 8;
        int c = i & 255;
        out[(r << 9) + peer_off + c] = v;
    }
}

static int alloc_bucket(Bucket& bk, int nblk, int max_rows, mcIpcMemHandle_t* h_data, mcIpcMemHandle_t* h_flag) {
    bk.nblk = nblk;
    bk.max_rows = max_rows;
    bk.slot_u4 = max_rows * kColsU4;
    bk.local_data = nullptr;
    bk.peer_data = nullptr;
    bk.local_flags = nullptr;
    bk.peer_flags = nullptr;
    bk.blk_seq = nullptr;

    size_t dbytes = (size_t)kSlots * bk.slot_u4 * sizeof(uint4);
    size_t fbytes = (size_t)kSlots * nblk * sizeof(uint64_t);
    size_t sbytes = (size_t)nblk * sizeof(uint64_t);

    if (mcMalloc((void**)&bk.local_data, dbytes) != mcSuccess) return -1;
    if (mcExtMallocWithFlags((void**)&bk.local_flags, fbytes, mcDeviceMallocFinegrained) != mcSuccess) return -2;
    if (mcMalloc((void**)&bk.blk_seq, sbytes) != mcSuccess) return -3;
    if (mcMemset(bk.local_flags, 0, fbytes) != mcSuccess) return -4;
    if (mcMemset(bk.blk_seq, 0, sbytes) != mcSuccess) return -5;
    if (mcIpcGetMemHandle(h_data, bk.local_data) != mcSuccess) return -6;
    if (mcIpcGetMemHandle(h_flag, bk.local_flags) != mcSuccess) return -7;
    return 0;
}

static int open_bucket(Bucket& bk, const mcIpcMemHandle_t* h_data, const mcIpcMemHandle_t* h_flag) {
    if (mcIpcOpenMemHandle((void**)&bk.peer_data, *h_data, mcIpcMemLazyEnablePeerAccess) != mcSuccess) return -1;
    if (mcIpcOpenMemHandle((void**)&bk.peer_flags, *h_flag, mcIpcMemLazyEnablePeerAccess) != mcSuccess) return -2;
    return 0;
}

static void free_bucket(Bucket& bk) {
    if (bk.peer_data) { mcIpcCloseMemHandle(bk.peer_data); bk.peer_data = nullptr; }
    if (bk.peer_flags) { mcIpcCloseMemHandle(bk.peer_flags); bk.peer_flags = nullptr; }
    if (bk.local_data) { mcFree(bk.local_data); bk.local_data = nullptr; }
    if (bk.local_flags) { mcFree(bk.local_flags); bk.local_flags = nullptr; }
    if (bk.blk_seq) { mcFree(bk.blk_seq); bk.blk_seq = nullptr; }
}

} // namespace

extern "C" {

int ljq_twin_ipc_size() {
    return (int)sizeof(mcIpcMemHandle_t);
}

int ljq_twin_alloc(int dev_id, int peer_dev_id, int is_odd, void** out_ctx, void* out_handles) {
    if (!out_ctx || !out_handles) return -1;
    *out_ctx = nullptr;
    int can = 0;
    if (mcDeviceCanAccessPeer(&can, dev_id, peer_dev_id) != mcSuccess || !can) return -10;
    if (mcSetDevice(dev_id) != mcSuccess) return -11;

    TwinCtx* ctx = new TwinCtx();
    memset(ctx, 0, sizeof(TwinCtx));
    ctx->rank = dev_id;
    ctx->peer = peer_dev_id;
    ctx->is_odd = is_odd & 1;

    mcIpcMemHandle_t* hs = reinterpret_cast<mcIpcMemHandle_t*>(out_handles);
    int rc = alloc_bucket(ctx->b[0], 4, kMaxRowsB0, &hs[0], &hs[1]);
    if (rc) { (void)mcGetLastError(); free_bucket(ctx->b[0]); delete ctx; return rc - 20; }
    rc = alloc_bucket(ctx->b[1], 8, kMaxRowsB1, &hs[2], &hs[3]);
    if (rc) { (void)mcGetLastError(); free_bucket(ctx->b[0]); free_bucket(ctx->b[1]); delete ctx; return rc - 30; }

    *out_ctx = ctx;
    return 0;
}

int ljq_twin_open(void* ctx_p, const void* peer_handles) {
    if (!ctx_p || !peer_handles) return -1;
    TwinCtx* ctx = reinterpret_cast<TwinCtx*>(ctx_p);
    if (mcSetDevice(ctx->rank) != mcSuccess) return -2;
    mcError_t pe = mcDeviceEnablePeerAccess(ctx->peer, 0);
    if (pe != mcSuccess && pe != mcErrorPeerAccessAlreadyEnabled) return -3;
    (void)mcGetLastError();

    const mcIpcMemHandle_t* hs = reinterpret_cast<const mcIpcMemHandle_t*>(peer_handles);
    int rc = open_bucket(ctx->b[0], &hs[0], &hs[1]);
    if (rc) return rc - 10;
    rc = open_bucket(ctx->b[1], &hs[2], &hs[3]);
    if (rc) return rc - 20;
    return 0;
}

int ljq_twin_join(void* ctx_p, const void* x, void* out, int rows, void* stream) {
    if (!ctx_p || rows <= 0 || rows > kMaxRowsB1) return -1;
    TwinCtx* ctx = reinterpret_cast<TwinCtx*>(ctx_p);
    Bucket& bk = (rows <= kMaxRowsB0) ? ctx->b[0] : ctx->b[1];
    k_twin_join_push<<<bk.nblk, 512, 0, (mcStream_t)stream>>>(
        reinterpret_cast<const uint4*>(x),
        reinterpret_cast<uint4*>(out),
        bk.peer_data,
        bk.local_data,
        bk.peer_flags,
        bk.local_flags,
        bk.blk_seq,
        rows,
        ctx->is_odd,
        bk.nblk,
        bk.slot_u4);
    return (int)mcGetLastError();
}

void ljq_twin_free(void* ctx_p) {
    if (!ctx_p) return;
    TwinCtx* ctx = reinterpret_cast<TwinCtx*>(ctx_p);
    mcSetDevice(ctx->rank);
    free_bucket(ctx->b[0]);
    free_bucket(ctx->b[1]);
    delete ctx;
}

} // extern "C"
