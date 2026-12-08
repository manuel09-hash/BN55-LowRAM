// A compute shader's float atomic adds to one word summed across the subgroup first, so one invocation of each subgroup makes the add. NVN's float atomic add
// (RED.F32 / ATOM.ADD.F32) is a compare-and-swap loop in the translator: a helper function taking the word's address and the value by pointer, which loads the
// word, adds the value as a float (with Maxwell's denormal flush), and retries the compare-and-swap while another invocation changed the word in between. When a
// whole subgroup adds to the same word every invocation retries the others' adds. Here a call of such a helper whose result is not used, whose address is the same
// for every invocation of the subgroup (made of constants, uniform and push constant reads, the workgroup's id and size, and arithmetic on them) and whose value
// variable is read by nothing else, gets the subgroup's sum (OpGroupNonUniformFAdd Reduce over the invocations that reach it) as its value and runs in the one
// invocation OpGroupNonUniformElect picks: the same total in another order of adds, as a float atomic add already is (denormal inputs are flushed after the sum
// instead of before). Compute modules only (a pixel shader's helper invocations would join the sum). After DroidPlay Core 571f6e2f (MIT), which matched the
// compare-and-swap loop of its translator's form in place; this library's loops are helper functions, so the rewrite is at the call: Ocarina of Time's luminance sum
// (6e28359aa3558f61) and probe filter (1bba09ec4bc8ff67) took 295 and 415 us of a OnePlus Pad 3's frame there, 34 and 160 after. Pure C (dm/tools/tests/test_fsum.py)
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { FS_OpCapability = 17, FS_OpTypeBool = 20, FS_OpTypeInt = 21, FS_OpTypeFloat = 22, FS_OpTypePointer = 32, FS_OpConstant = 43, FS_OpFunction = 54,
       FS_OpFunctionParameter = 55, FS_OpFunctionEnd = 56, FS_OpFunctionCall = 57, FS_OpVariable = 59, FS_OpLoad = 61, FS_OpStore = 62, FS_OpAccessChain = 65,
       FS_OpInBoundsAccessChain = 66, FS_OpDecorate = 71, FS_OpVectorShuffle = 79, FS_OpCompositeExtract = 81, FS_OpCompositeInsert = 82, FS_OpBitcast = 124,
       FS_OpFAdd = 129, FS_OpPhi = 245, FS_OpLoopMerge = 246, FS_OpSelectionMerge = 247, FS_OpLabel = 248, FS_OpBranch = 249, FS_OpBranchConditional = 250,
       FS_OpAtomicCompareExchange = 230, FS_OpGroupNonUniformElect = 333, FS_OpGroupNonUniformFAdd = 350, FS_OpEntryPoint = 15 };
enum { FS_MAXCALL = 64, FS_PER_CALL = 48 };   // calls rewritten at most in a module; words each adds at most (44 with its call)

typedef struct { const uint32_t *w; size_t nw; uint32_t bound; uint32_t *def, *stv, *cls, *bi; uint8_t *uni; } fs_mod;   // bi: a variable's BuiltIn + 1; uni: 0 unknown, 1 yes, 2 no, 3 looking
static inline const uint32_t *fs_d(const fs_mod *M, uint32_t id) { return id < M->bound && M->def[id] ? M->w + M->def[id] - 1 : NULL; }
// A pointer whose loads read the same value in every invocation of a subgroup: into uniform, uniform constant or push constant memory, or a built-in of the
// workgroup (size, count, id), through indices that are such values themselves
static int fs_uniform(fs_mod *M, uint32_t id, int depth);
static inline int fs_uptr(fs_mod *M, uint32_t p, int depth) {
    const uint32_t *x = fs_d(M, p); if (!x || depth > 24) return 0;
    uint32_t op = x[0] & 0xffff, n = x[0] >> 16;
    if (op == FS_OpVariable) { uint32_t c = M->cls[p] - 1, b = M->bi[p] - 1; return c == 0 || c == 2 || c == 9 || (c == 1 && (b == 24 || b == 25 || b == 26)); }
    if (op == FS_OpAccessChain || op == FS_OpInBoundsAccessChain) { if (!fs_uptr(M, x[3], depth + 1)) return 0; for (uint32_t k = 4; k < n; k++) if (!fs_uniform(M, x[k], depth + 1)) return 0; return 1; }
    return 0;
}
static int fs_uniform(fs_mod *M, uint32_t id, int depth) {
    if (id >= M->bound) return 0;
    if (M->uni[id] == 1 || M->uni[id] == 2) return M->uni[id] == 1;
    if (M->uni[id] == 3 || depth > 24) return 0;
    const uint32_t *x = fs_d(M, id); if (!x) return 0;
    uint32_t op = x[0] & 0xffff, n = x[0] >> 16; int r = 0;
    M->uni[id] = 3;
    if (op >= 41 && op <= 46) r = 1;                                                       // constants
    else if (op == FS_OpLoad) {
        const uint32_t *p = fs_d(M, x[3]);
        if (p && (p[0] & 0xffff) == FS_OpVariable && M->cls[x[3]] == 7 + 1) {   // a Function variable: the store before the load in its block, else its one store
            uint32_t v = 0; size_t at = (size_t)(x - M->w);
            for (size_t j = 5, last = 0; j < at; j += M->w[j] >> 16) {   // (forward to at: the last store to it since the block's label)
                uint32_t op2 = M->w[j] & 0xffff;
                if (op2 == FS_OpLabel) last = 0, v = 0;
                else if (op2 == FS_OpStore && M->w[j + 1] == x[3]) { v = M->w[j + 2]; last = j; }
                (void)last;
            }
            if (!v && M->stv[x[3]] != ~0u) v = M->stv[x[3]];
            r = v && fs_uniform(M, v, depth + 1);
        }
        else r = fs_uptr(M, x[3], depth + 1);
    }
    else if (op == FS_OpCompositeExtract) r = fs_uniform(M, x[3], depth + 1);
    else if (op == FS_OpCompositeInsert || op == FS_OpVectorShuffle) r = fs_uniform(M, x[3], depth + 1) && fs_uniform(M, x[4], depth + 1);
    else if (op == 80 || op == 83 || op == FS_OpBitcast || (op >= 109 && op <= 123) || (op >= 126 && op <= 202 && op != 156 && op != 157)) {   // composite, copy, conversions, arithmetic, logic
        r = 1; for (uint32_t k = 3; k < n && r; k++) r = fs_uniform(M, x[k], depth + 1);
    }
    M->uni[id] = r ? 1 : 2;
    return r;
}

// A Function variable of the function in [fs, fe) that is only stored to (the helper's old value kept by the translator and never read)
static inline int fs_dead_var(const fs_mod *M, uint32_t v, size_t fs, size_t fe) {
    if (v >= M->bound || M->cls[v] != 7 + 1) return 0;
    for (size_t j = fs; j < fe; j += M->w[j] >> 16) {
        uint32_t n = M->w[j] >> 16, op = M->w[j] & 0xffff;
        for (uint32_t k = 1; k < n; k++) if (M->w[j + k] == v && !(op == FS_OpStore && k == 1) && !(op == FS_OpVariable && k == 2)) return 0;
    }
    return 1;
}

// The module w (nw words) with each such call rewritten: malloc'd, *out_nw words, *ncalls the calls; NULL when there is none (or not a compute module, or a module
// without what the rewrite needs)
static inline uint32_t *vka_fsum_spv(const uint32_t *w, size_t nw, size_t *out_nw, int *ncalls) {
    *ncalls = 0; *out_nw = 0;
    if (nw < 5 || w[0] != 0x07230203u || w[1] < 0x10300) return NULL;   // the group operations need SPIR-V 1.3
    uint32_t bound = w[3];
    uint32_t *sc = calloc((size_t)bound * 5, sizeof *sc); uint8_t *uni = calloc(bound, 1); if (!sc || !uni) { free(sc); free(uni); return NULL; }
    fs_mod M = {w, nw, bound, sc, sc + bound, sc + 2 * (size_t)bound, sc + 3 * (size_t)bound, uni};
    uint32_t *fnat = sc + 4 * (size_t)bound;   // a function's OpFunction word + 1
    size_t i_fn = 0, i_cap = 0; uint32_t uty = 0, bty = 0, c3 = 0; int has61 = 0, has63 = 0, compute = 1, entries = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (!n || i + n > nw) { free(sc); free(uni); return NULL; }
        if (op == FS_OpCapability && n == 2) { if (!i_cap) i_cap = i; if (x[1] == 61) has61 = 1; if (x[1] == 63) has63 = 1; }
        if (op == FS_OpEntryPoint) { entries++; if (x[1] != 5) compute = 0; }   // GLCompute only
        if (op == FS_OpFunction && !i_fn) i_fn = i;
        if (op == FS_OpFunction && x[2] < bound) fnat[x[2]] = (uint32_t)i + 1;
        if (op == FS_OpTypeInt && n == 4 && x[2] == 32 && x[3] == 0 && !uty) uty = x[1];
        if (op == FS_OpTypeBool && n == 2 && !bty) bty = x[1];
        if (op >= 19 && op <= 39 && n >= 2 && x[1] < bound) M.def[x[1]] = (uint32_t)i + 1;
        else if (op == FS_OpLabel && n == 2 && x[1] < bound) M.def[x[1]] = (uint32_t)i + 1;
        else if (n >= 3 && x[2] < bound && ((op >= 41 && op <= 46) || op == 50 || op == 51 || op == 52 || op == 54 || op == 55 || op == 57 || op == 59 || op == 61 || op == 65 ||
                 op == 66 || (op >= 77 && op <= 83) || (op >= 109 && op <= 202) || (op >= 227 && op <= 242) || op == 245 || (op >= 333 && op <= 366))) M.def[x[2]] = (uint32_t)i + 1;
        if (op == FS_OpVariable && n >= 4 && x[2] < bound) M.cls[x[2]] = x[3] + 1;
        if (op == FS_OpDecorate && n >= 4 && x[2] == 11 && x[1] < bound) M.bi[x[1]] = x[3] + 1;   // BuiltIn
        if (op == FS_OpConstant && n == 4 && x[1] == uty && uty && x[3] == 3 && !c3) c3 = x[2];
        if (op == FS_OpStore && n >= 3 && x[1] < bound) M.stv[x[1]] = M.stv[x[1]] ? ~0u : x[2];
        i += n;
    }
    if (!compute || !entries || !i_fn || !uty || !bty || !i_cap) { free(sc); free(uni); return NULL; }
    // the helpers: two pointer parameters, one compare-and-swap, one float add, no other atomic or call, stores only into its own Function variables, a loop
    #define FS_HELPER_MAX 8
    uint32_t hf[FS_HELPER_MAX], hfty[FS_HELPER_MAX]; int nh = 0;
    for (size_t i = i_fn; i < nw && nh < FS_HELPER_MAX; ) {
        size_t s = i, e = i; for (; e < nw; e += w[e] >> 16) if ((w[e] & 0xffff) == FS_OpFunctionEnd) { e += w[e] >> 16; break; }
        i = e;
        int np = 0, ncas = 0, nadd = 0, bad = 0, loop = 0; uint32_t par[2] = {0}, fty = 0;
        for (size_t j = s; j < e; j += w[j] >> 16) {
            uint32_t op = w[j] & 0xffff; const uint32_t *x = w + j;
            if (op == FS_OpFunctionParameter) { if (np < 2) par[np] = x[2]; np++; }
            else if (op == FS_OpAtomicCompareExchange) ncas++;
            else if (op >= 227 && op <= 242) bad = 1;
            else if (op == FS_OpFAdd) { nadd++; fty = x[1]; }
            else if (op == FS_OpFunctionCall) bad = 1;
            else if (op == FS_OpLoopMerge) loop = 1;
            else if (op == FS_OpStore) { const uint32_t *v = fs_d(&M, x[1]); if (!v || (v[0] & 0xffff) != FS_OpVariable || M.cls[x[1]] != 7 + 1 || (size_t)(v - w) < s || (size_t)(v - w) >= e) bad = 1; }
        }
        if (np != 2 || ncas != 1 || nadd != 1 || bad || !loop) continue;
        int pok = 1;
        for (int q = 0; q < 2; q++) { const uint32_t *p = fs_d(&M, par[q]); const uint32_t *pt = p ? fs_d(&M, p[1]) : NULL; const uint32_t *it = pt && (pt[0] & 0xffff) == FS_OpTypePointer ? fs_d(&M, pt[3]) : NULL;
            if (!it || it[0] != (4u << 16 | FS_OpTypeInt) || it[2] != 32) pok = 0; }
        const uint32_t *ft = fs_d(&M, fty);
        if (!pok || !ft || ft[0] != (3u << 16 | FS_OpTypeFloat) || ft[2] != 32) continue;
        hfty[nh] = fty; hf[nh++] = w[s + 2];
    }
    if (!nh) { free(sc); free(uni); return NULL; }
    // the calls: result unused; the address variable stored once with a subgroup-uniform value; the value variable read by nothing else in the caller
    size_t at[FS_MAXCALL]; uint32_t afty[FS_MAXCALL]; int nc = 0;
    size_t fs0 = 0, fe0 = 0;   // the current function's range
    for (size_t i = i_fn; i < nw && nc < FS_MAXCALL; i += w[i] >> 16) {
        if ((w[i] & 0xffff) == FS_OpFunction) { fs0 = i; for (fe0 = i; fe0 < nw && (w[fe0] & 0xffff) != FS_OpFunctionEnd; fe0 += w[fe0] >> 16) {} }
        if (w[i] != (6u << 16 | FS_OpFunctionCall)) continue;
        int h = -1; for (int q = 0; q < nh; q++) if (w[i + 3] == hf[q]) h = q;
        if (h < 0) continue;
        uint32_t r = w[i + 2], pa = w[i + 4], pv = w[i + 5];
        if (M.cls[pa] != 7 + 1 || M.cls[pv] != 7 + 1 || !M.stv[pa] || M.stv[pa] == ~0u || !fs_uniform(&M, M.stv[pa], 0)) continue;
        int used = 0;   // r anywhere else but a store into a Function variable nothing reads, pv but in its stores and this call (conservative: any word of that value)
        for (size_t j = fs0; j < fe0 && !used; j += w[j] >> 16) {
            if (j == i) continue;
            uint32_t n = w[j] >> 16, op = w[j] & 0xffff;
            if (op == FS_OpStore && n >= 3 && w[j + 2] == r && fs_dead_var(&M, w[j + 1], fs0, fe0)) continue;
            for (uint32_t k = 1; k < n && !used; k++) { if (w[j + k] == r) used = 1; if (w[j + k] == pv && !(op == FS_OpStore && k == 1) && !(op == FS_OpVariable && k == 2)) used = 1; }
        }
        if (used) continue;
        // its block: not a loop header, not ended by a loop merge
        size_t lb = 0; for (size_t j = fs0; j < i; j += w[j] >> 16) if ((w[j] & 0xffff) == FS_OpLabel) lb = j;
        int hdr = 0; for (size_t j = i; j < fe0; j += w[j] >> 16) { uint32_t op = w[j] & 0xffff; if (op == FS_OpLabel) break; if (op == FS_OpLoopMerge) hdr = 1; }
        for (size_t j = fs0; j < fe0 && !hdr && lb; j += w[j] >> 16) if ((w[j] & 0xffff) == FS_OpLoopMerge && w[j + 2] == w[lb + 1]) hdr = 1;   // a continue target
        if (hdr || !lb) continue;
        at[nc] = i; afty[nc++] = hfty[h];
    }
    if (!nc) { free(sc); free(uni); return NULL; }
    uint32_t nb = bound, k3 = c3 ? c3 : nb++;
    size_t cap = nw + 8 + (size_t)nc * FS_PER_CALL;
    uint32_t *o = malloc(cap * 4);
    uint32_t *ren = calloc(bound, sizeof *ren);   // a block label whose end moved into a new block → that block
    if (!o || !ren) { free(o); free(ren); free(sc); free(uni); return NULL; }
    size_t k = 0; uint32_t cur = 0;   // the input block being copied
    for (int q = 0; q < 5; q++) o[k++] = w[q];
    int ci = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (i == i_cap) { if (!has61) { o[k++] = 2u << 16 | FS_OpCapability; o[k++] = 61; } if (!has63) { o[k++] = 2u << 16 | FS_OpCapability; o[k++] = 63; } }
        if (i == i_fn && !c3) { o[k++] = 4u << 16 | FS_OpConstant; o[k++] = uty; o[k++] = k3; o[k++] = 3; }
        if (op == FS_OpLabel) cur = w[i + 1];
        if (ci < nc && i == at[ci]) {
            uint32_t ity = 0; { const uint32_t *p = fs_d(&M, w[i + 5]); const uint32_t *pt = fs_d(&M, p[1]); ity = pt[3]; }
            uint32_t F = afty[ci], vi = nb++, vf = nb++, s = nb++, si = nb++, e = nb++, t = nb++, m = nb++;
            o[k++] = 4u << 16 | FS_OpLoad; o[k++] = ity; o[k++] = vi; o[k++] = w[i + 5];
            o[k++] = 4u << 16 | FS_OpBitcast; o[k++] = F; o[k++] = vf; o[k++] = vi;
            o[k++] = 6u << 16 | FS_OpGroupNonUniformFAdd; o[k++] = F; o[k++] = s; o[k++] = k3; o[k++] = 0; o[k++] = vf;   // Reduce
            o[k++] = 4u << 16 | FS_OpBitcast; o[k++] = ity; o[k++] = si; o[k++] = s;
            o[k++] = 3u << 16 | FS_OpStore; o[k++] = w[i + 5]; o[k++] = si;
            o[k++] = 4u << 16 | FS_OpGroupNonUniformElect; o[k++] = bty; o[k++] = e; o[k++] = k3;
            o[k++] = 3u << 16 | FS_OpSelectionMerge; o[k++] = m; o[k++] = 0;
            o[k++] = 4u << 16 | FS_OpBranchConditional; o[k++] = e; o[k++] = t; o[k++] = m;
            o[k++] = 2u << 16 | FS_OpLabel; o[k++] = t;
            for (uint32_t q = 0; q < n; q++) o[k++] = w[i + q];
            o[k++] = 2u << 16 | FS_OpBranch; o[k++] = m;
            o[k++] = 2u << 16 | FS_OpLabel; o[k++] = m;
            if (cur < bound) ren[cur] = m;   // the input block's end is now in m (in the last m when it holds more calls)
            ci++; i += n; continue;
        }
        if (op == FS_OpStore && n >= 3) {   // the old value into a variable nothing reads: the call is in its own block now, so the store goes
            int drop = 0; for (int q = 0; q < nc && !drop; q++) drop = w[i + 2] == w[at[q] + 2];
            if (drop) { i += n; continue; }
        }
        for (uint32_t q = 0; q < n; q++) o[k++] = w[i + q];
        i += n;
    }
    // phis naming a split block as their parent now name the block its end went to (the last one made from it)
    for (size_t j = 5; j < k; j += o[j] >> 16) {
        if ((o[j] & 0xffff) != FS_OpPhi) continue;
        for (uint32_t p = 4; p < (o[j] >> 16); p += 2) { uint32_t b = o[j + p]; if (b < bound && ren[b]) o[j + p] = ren[b]; }
    }
    o[3] = nb; *out_nw = k; *ncalls = nc;
    free(ren); free(sc); free(uni);
    return o;
}
