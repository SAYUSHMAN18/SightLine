// SightLine v2.0 - 3DFoV cosine-cone fusion + Z-buffered ray-tapered-capsule intersection (PRD Listing C.1).
// STATUS: syntax-checked on host with cuda/cuda_shim.h (see scripts/check_cuda_syntax.sh). NOT compiled with nvcc,
// NOT run on a GPU. Numerics must be validated against sightline/core/raycast.py (the CPU reference, which is tested).
//
// Differences from PRD Listing C.1 (all mirrored in the CPU reference):
//  1. Self-exclusion compares capsule.person_id with the *subject's person_id* (listing used blockIdx.x, which conflates
//     slot index and person id).
//  2. Rays with t<0 at closest approach re-project the origin on the segment (capsule behind the eye cannot hit).
//  3. p_k = s(u*) (closest-approach point, Eq 7.4) rather than the capsule midpoint.
//  4. Depth consistency compares capsule camera-Z to the Z-map (Z_map is camera-Z, not ray range).
//  5. Block reduction is explicit (shared memory), tie-break = score, then anatomical priority within `score_margin`.
#include <cuda_runtime.h>
#include <math.h>

struct TaperedCapsule { float3 a, b; float ra, rb; int zone_id; int person_id; int priority; int sub_zone; };
struct HitResult { int capsule_idx; float t; float score; float3 point; };
struct Subject { float3 origin, ray; float unc_tan; int person_id; };
struct FusionParams { float cos_phi_max, gamma, alpha, beta, delta, tau_abstain, tie_window, score_margin, depth_sigma; };
struct Intrinsics { float fx, fy, cx, cy; int img_w, img_h; };

__device__ __forceinline__ float3 operator+(float3 p, float3 q) { return make_float3(p.x + q.x, p.y + q.y, p.z + q.z); }
__device__ __forceinline__ float3 operator-(float3 p, float3 q) { return make_float3(p.x - q.x, p.y - q.y, p.z - q.z); }
__device__ __forceinline__ float3 operator*(float3 p, float s) { return make_float3(p.x * s, p.y * s, p.z * s); }
__device__ __forceinline__ float dot3(float3 p, float3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; }
__device__ __forceinline__ float len3(float3 p) { return sqrtf(dot3(p, p)); }

__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

// Bilinear sample of a (h,w) map defined over the full image at pixel (u,v). Out-of-image -> 0.
__device__ float sample_map(const float* m, int w, int h, float u, float v, int img_w, int img_h) {
    if (m == nullptr) return 0.f;
    float x = u / img_w * w - 0.5f, y = v / img_h * h - 0.5f;
    if (x < -0.5f || y < -0.5f || x > w - 0.5f || y > h - 0.5f) return 0.f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y); float fx = x - x0, fy = y - y0;
    auto g = [&](int i, int j) { i = min(max(i, 0), w - 1); j = min(max(j, 0), h - 1); return m[j * w + i]; };
    return g(x0, y0) * (1 - fx) * (1 - fy) + g(x0 + 1, y0) * fx * (1 - fy) + g(x0, y0 + 1) * (1 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy;
}

// Closest approach between ray (t>=0) and tapered capsule axis. Returns t (>=0), sdf, u* via refs.
__device__ __forceinline__ float ray_capsule_closest(float3 o, float3 v, const TaperedCapsule& c, float& sdf, float& u_out) {
    float3 ab = c.b - c.a; float ab2 = fmaxf(dot3(ab, ab), 1e-8f); float3 ao = o - c.a;
    float vv = dot3(v, v), va = dot3(v, ab), denom = fmaxf(vv * ab2 - va * va, 1e-6f);
    float u = clampf((vv * dot3(ao, ab) - va * dot3(ao, v)) / denom, 0.f, 1.f);
    float t = dot3((c.a + ab * u) - o, v) / vv;
    if (t < 0.f) { u = clampf(dot3(ao, ab) / ab2, 0.f, 1.f); t = 0.f; }
    float3 p_ray = o + v * t, p_seg = c.a + ab * u;
    sdf = len3(p_ray - p_seg) - (c.ra + u * (c.rb - c.ra));
    u_out = u;
    return t;
}

// One block per subject; threads stride over capsules; shared-memory reduction picks the Z-buffer winner.
// Launch: fuse_3dfov_zbuffer_kernel<<<num_subjects, 128>>>(...)
__global__ void fuse_3dfov_zbuffer_kernel(const Subject* subjects, const TaperedCapsule* caps, int num_caps,
                                          const float* heatmaps, int hm_w, int hm_h,        // [subject][hm_h*hm_w]
                                          const float* depth_map, int dm_w, int dm_h, Intrinsics K,
                                          FusionParams P, HitResult* out) {
    const int s = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const Subject sub = subjects[s];
    const float3 o = sub.origin, v = sub.ray;
    __shared__ float sh_t[128], sh_score[128]; __shared__ int sh_idx[128], sh_pri[128]; __shared__ float3 sh_pt[128];
    float best_t = 1e9f, best_score = 0.f; int best_idx = -1, best_pri = 99; float3 best_pt = make_float3(0, 0, 0);
    // Per-thread running winner uses the same rule as the final reduction (see better()).
    auto better = [&](float t, float sc, int pri, float bt, float bs, int bp, int bi) {
        if (bi < 0) return true;
        if (t < bt - P.tie_window) return true;                 // clearly nearer
        if (t > bt + P.tie_window) return false;                // clearly farther
        if (sc > bs + P.score_margin) return true;              // within tie window: score decides ...
        if (sc < bs - P.score_margin) return false;
        return pri < bp || (pri == bp && sc > bs);              // ... priority only breaks near-ties
    };
    for (int k = tid; k < num_caps; k += nt) {
        const TaperedCapsule c = caps[k];
        if (c.person_id == sub.person_id) continue;             // exclude self body
        float sdf, u; float t = ray_capsule_closest(o, v, c, sdf, u);
        if (!(t > 0.f) || sdf > sub.unc_tan * t) continue;      // miss (cone widens with distance)
        float3 pk = c.a + (c.b - c.a) * u; float3 d = pk - o; float dk = len3(d);
        if (dk < 1e-6f) continue;
        float cosphi = dot3(v, d) / dk;
        float w = powf(fmaxf(0.f, (cosphi - P.cos_phi_max) / (1.f - P.cos_phi_max)), P.gamma);
        if (w <= 0.f) continue;                                 // distractor outside the 3DFoV cone
        float zc = fmaxf(pk.z, 1e-6f), pu = K.fx * pk.x / zc + K.cx, pv = K.fy * pk.y / zc + K.cy;
        float h = sample_map(heatmaps ? heatmaps + (size_t)s * hm_w * hm_h : nullptr, hm_w, hm_h, pu, pv, K.img_w, K.img_h);
        float zmap = sample_map(depth_map, dm_w, dm_h, pu, pv, K.img_w, K.img_h);
        float cdep = depth_map ? (zmap > 0.f ? expf(-fabsf(pk.z - zmap) / P.depth_sigma) : 0.f) : 1.f;
        float isdf = expf(-fmaxf(0.f, sdf) / (sub.unc_tan * t + 1e-4f));
        float score = w * (P.alpha * h + P.beta * cdep + P.delta * isdf);
        if (score > P.tau_abstain && better(t, score, c.priority, best_t, best_score, best_pri, best_idx)) {
            best_t = t; best_score = score; best_idx = k; best_pri = c.priority; best_pt = o + v * t;
        }
    }
    sh_t[tid] = best_t; sh_score[tid] = best_score; sh_idx[tid] = best_idx; sh_pri[tid] = best_pri; sh_pt[tid] = best_pt;
    __syncthreads();
    // Tree reduction is not associative under a tie window, so thread 0 folds serially (128 items; negligible).
    if (tid == 0) {
        float bt = 1e9f, bs = 0.f; int bi = -1, bp = 99; float3 bpt = make_float3(0, 0, 0);
        for (int i = 0; i < nt; ++i) {
            if (sh_idx[i] < 0) continue;
            if (better(sh_t[i], sh_score[i], sh_pri[i], bt, bs, bp, bi)) { bt = sh_t[i]; bs = sh_score[i]; bi = sh_idx[i]; bp = sh_pri[i]; bpt = sh_pt[i]; }
        }
        out[s].capsule_idx = bi; out[s].t = bt; out[s].score = bs; out[s].point = bpt;   // idx<0 => background / abstain
    }
}
// NOTE: z_buffer_rank (rank of the winner among all hits) is computed on the host from a second pass or by
// emitting all hits; the CPU reference does this. Add a hits[] output buffer if GPU-side rank is required.
