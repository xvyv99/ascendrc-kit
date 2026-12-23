#include "graph_opt.hpp"
#include "buffer.hpp"
#include "context.hpp"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cstring>
#include <unordered_map>

namespace ggml_ascendrc {

namespace {

static bool is_f32_contig(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool is_same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    return a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] &&
           a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3];
}

static bool is_norm_weight(const ggml_tensor * w, int64_t cols, int64_t x_ne1, int64_t total_rows) {
    if (!is_f32_contig(w) || w->ne[0] != cols || w->ne[2] != 1 || w->ne[3] != 1) return false;
    if (w->ne[1] == 1) return true;
    return w->ne[1] == x_ne1 && w->ne[1] <= 16 && (w->ne[1] * cols) <= 8192 &&
           (total_rows % w->ne[1]) == 0;
}

static bool get_pure_scale(const ggml_tensor * t, float * out_scale) {
    if (t == nullptr || t->op != GGML_OP_SCALE || !is_f32_contig(t)) return false;
    float s = 0.0f, b = 0.0f;
    std::memcpy(&s, t->op_params, sizeof(float));
    std::memcpy(&b, t->op_params + sizeof(float), sizeof(float));
    if (b != 0.0f) return false;
    *out_scale = s;
    return true;
}

}  // namespace

void optimize_graph(AscendRCContext * ctx,
                    ggml_cgraph * cgraph,
                    ggml_backend_graph_optimize_params * params) {
    // ggml_backend_sched invokes optimize_graph() once per split using monotonically increasing
    // views into the parent graph->nodes[] array. Clear only when a new graph (or split 0) starts
    // so earlier splits do NOT lose their fused_nodes entries!
    if (cgraph == nullptr || cgraph->nodes == nullptr ||
        static_cast<const void *>(cgraph->nodes) <= ctx->last_opt_nodes_ptr) {
        ctx->fused_nodes.clear();
        ctx->opt_nodes_lo = nullptr;
        ctx->opt_nodes_hi = nullptr;
    }
    ctx->last_opt_nodes_ptr = (cgraph != nullptr) ? static_cast<const void *>(cgraph->nodes) : nullptr;
    if (cgraph != nullptr && cgraph->nodes != nullptr) {
        const void * np = static_cast<const void *>(cgraph->nodes);
        if (ctx->opt_nodes_lo == nullptr || np < ctx->opt_nodes_lo) ctx->opt_nodes_lo = np;
        if (ctx->opt_nodes_hi == nullptr || np > ctx->opt_nodes_hi) ctx->opt_nodes_hi = np;
    }
    ctx->optimized_graph = cgraph;
    if (ctx->disable_fusion || cgraph == nullptr || params == nullptr) {
        ctx->fused_nodes.clear();
        ctx->opt_nodes_lo = nullptr;
        ctx->opt_nodes_hi = nullptr;
        return;
    }

    // Count consumer references across all nodes in the graph so we never drop a live intermediate.
    std::unordered_map<const ggml_tensor *, int> refcount;
    refcount.reserve(static_cast<size_t>(cgraph->n_nodes) * 2);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] != nullptr) {
                refcount[node->src[s]]++;
            }
        }
    }

    // Fuse:
    //   1) ADD(x, res) -> RMS_NORM(add) -> MUL(norm, w)   => asckit_llm_add_rms_norm_f32(x, res, w, out_norm=mul, out_sum=add)
    //   2) ADD(x, res) -> RMS_NORM(add)                   => asckit_llm_add_rms_norm_f32(x, res, nullptr, out_norm=norm, out_sum=add)
    //   3) RMS_NORM(x) -> MUL(norm, w) [1D or 2D w]       => asckit_core_rms_norm_wrows_f32
    //   7) MUL(experts, w) -> n_exp VIEWs -> ADD chain    => asckit_llm_moe_weighted_sum_f32
    //   8) SIGMOID + SCALE(2.0) -> DSV4_HC_POST (+ shared SCALE(1/hc) + SILU)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * n0 = cgraph->nodes[i];
        if (n0 == nullptr || ctx->fused_nodes.count(n0) != 0) continue;

        // Pattern 7: MoE weighted sum: MUL(experts[E, n_exp, nt], w[1, n_exp, nt]) -> n_exp VIEWs -> (n_exp-1) ADDs.
        if (n0->op == GGML_OP_MUL &&
            is_f32_contig(n0) &&
            n0->src[0] != nullptr && n0->src[1] != nullptr &&
            is_f32_contig(n0->src[0]) && is_f32_contig(n0->src[1]) &&
            n0->src[0]->ne[3] == 1 && n0->src[1]->ne[0] == 1 &&
            n0->src[1]->ne[1] == n0->src[0]->ne[1] &&
            n0->src[1]->ne[2] == n0->src[0]->ne[2] &&
            n0->src[1]->ne[3] == 1 &&
            n0->src[0]->ne[1] >= 2 && n0->src[0]->ne[1] <= 32 &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int64_t E     = n0->src[0]->ne[0];
            const int64_t n_exp = n0->src[0]->ne[1];
            const int64_t nt    = n0->src[0]->ne[2];
            if (refcount[n0] == n_exp && nt >= 1 && E >= 1) {
                ggml_tensor * views[32] = {};
                int v_found = 0;
                bool ok = true;
                int scan = i + 1;
                while (v_found < n_exp && scan < cgraph->n_nodes) {
                    ggml_tensor * v = cgraph->nodes[scan++];
                    if (v == nullptr || v->op != GGML_OP_VIEW || v->src[0] != n0 ||
                        v->type != GGML_TYPE_F32 || v->ne[0] != E || v->ne[1] != nt ||
                        v->ne[2] != 1 || v->ne[3] != 1 ||
                        v->nb[0] != sizeof(float) || v->nb[1] != n0->nb[2] ||
                        (v->flags & GGML_TENSOR_FLAG_OUTPUT) || refcount[v] != 1) {
                        ok = false;
                        break;
                    }
                    const size_t expected_off = static_cast<size_t>(v_found) * n0->nb[1];
                    if (v->view_offs != expected_off) {
                        ok = false;
                        break;
                    }
                    views[v_found++] = v;
                }
                if (ok && v_found == n_exp) {
                    ggml_tensor * adds[32] = {};
                    ggml_tensor * acc = views[0];
                    int a_found = 0;
                    for (int k = 1; k < n_exp && scan < cgraph->n_nodes; ++k) {
                        ggml_tensor * ad = cgraph->nodes[scan++];
                        if (ad == nullptr || ad->op != GGML_OP_ADD || !is_f32_contig(ad) ||
                            ad->ne[0] != E || ad->ne[1] != nt || ad->ne[2] != 1 || ad->ne[3] != 1 ||
                            !((ad->src[0] == acc && ad->src[1] == views[k]) ||
                              (ad->src[1] == acc && ad->src[0] == views[k]))) {
                            ok = false;
                            break;
                        }
                        if (k + 1 < n_exp && ((ad->flags & GGML_TENSOR_FLAG_OUTPUT) || refcount[ad] != 1)) {
                            ok = false;
                            break;
                        }
                        adds[a_found++] = ad;
                        acc = ad;
                    }
                    if (ok && a_found == n_exp - 1) {
                        AscendRCContext::FusedAddRmsInfo skip;
                        skip.skip_node = true;
                        ctx->fused_nodes[n0] = skip;
                        for (int k = 0; k < a_found - 1; ++k) {
                            ctx->fused_nodes[adds[k]] = skip;
                        }
                        AscendRCContext::FusedAddRmsInfo fused;
                        fused.is_moe_wsum = true;
                        fused.w_node      = n0->src[0];  // experts [E, n_exp, nt]
                        fused.add_node    = n0->src[1];  // weights [1, n_exp, nt]
                        ggml_tensor * last = adds[a_found - 1];
                        ctx->fused_nodes[last] = fused;
                        if (params->add_alloc_dep) {
                            params->add_alloc_dep(params->user_data, n0->src[0], last);
                            params->add_alloc_dep(params->user_data, n0->src[1], last);
                        }
                        i = scan - 1;
                        continue;
                    }
                }
            }
        }

        // Pattern 8a: SCALE(raw, pre_s) -> VIEW(lo) -> SILU(lo)  AND  VIEW(inj) -> SIGMOID -> SCALE(2.0) -> DSV4_HC_POST
        if (n0->op == GGML_OP_DSV4_HC_POST && n0->src[3] == nullptr &&
            n0->src[2] != nullptr && is_f32_contig(n0->src[2])) {
            float sc2 = 0.0f;
            ggml_tensor * n_sc2 = n0->src[2];
            if (get_pure_scale(n_sc2, &sc2) && sc2 == 2.0f &&
                refcount[n_sc2] == 1 && !(n_sc2->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                n_sc2->src[0] != nullptr && n_sc2->src[0]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(n_sc2->src[0]) == GGML_UNARY_OP_SIGMOID &&
                is_f32_contig(n_sc2->src[0]) &&
                refcount[n_sc2->src[0]] == 1 && !(n_sc2->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                ggml_tensor * n_sig = n_sc2->src[0];
                ggml_tensor * inj   = n_sig->src[0];
                if (inj != nullptr && is_f32_contig(inj)) {
                    AscendRCContext::FusedAddRmsInfo skip;
                    skip.skip_node = true;
                    ctx->fused_nodes[n_sig] = skip;
                    ctx->fused_nodes[n_sc2] = skip;

                    AscendRCContext::FusedAddRmsInfo fused;
                    fused.is_hc_sig2 = true;
                    fused.w_node     = inj;
                    fused.src_byte_off = 0;
                    fused.pre_scale  = 1.0f;

                    // Also try folding shared upstream SCALE(lo_inject, 1/hc) if BOTH consumers (SILU + HC_POST) match!
                    if (inj->op == GGML_OP_VIEW && inj->src[0] != nullptr &&
                        !(inj->flags & GGML_TENSOR_FLAG_OUTPUT) && refcount[inj] == 1) {
                        ggml_tensor * raw_sc = inj->src[0];
                        float pre_s = 0.0f;
                        if (get_pure_scale(raw_sc, &pre_s) && pre_s != 0.0f &&
                            refcount[raw_sc] == 2 && !(raw_sc->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ctx->fused_nodes.count(raw_sc) == 0 && raw_sc->src[0] != nullptr &&
                            is_f32_contig(raw_sc->src[0])) {
                            // Find the other view -> SILU consumer of raw_sc.
                            ggml_tensor * lo_view = nullptr;
                            ggml_tensor * lo_silu = nullptr;
                            for (int j = 0; j < cgraph->n_nodes; ++j) {
                                ggml_tensor * c = cgraph->nodes[j];
                                if (c == nullptr || c == inj) continue;
                                if (c->op == GGML_OP_VIEW && c->src[0] == raw_sc &&
                                    is_f32_contig(c) && refcount[c] == 1 &&
                                    !(c->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                                    lo_view = c;
                                }
                            }
                            if (lo_view != nullptr) {
                                for (int j = 0; j < cgraph->n_nodes; ++j) {
                                    ggml_tensor * c = cgraph->nodes[j];
                                    if (c != nullptr && c->op == GGML_OP_UNARY &&
                                        ggml_get_unary_op(c) == GGML_UNARY_OP_SILU &&
                                        c->src[0] == lo_view && is_f32_contig(c) &&
                                        ctx->fused_nodes.count(c) == 0) {
                                        lo_silu = c;
                                        break;
                                    }
                                }
                            }
                            if (lo_silu != nullptr) {
                                ggml_tensor * raw_mm = raw_sc->src[0];
                                ctx->fused_nodes[raw_sc] = skip;
                                fused.w_node       = raw_mm;
                                fused.src_byte_off = inj->view_offs;
                                fused.pre_scale    = pre_s;

                                AscendRCContext::FusedAddRmsInfo fsilu;
                                fsilu.is_scale_silu = true;
                                fsilu.w_node        = raw_mm;
                                fsilu.src_byte_off  = lo_view->view_offs;
                                fsilu.pre_scale     = pre_s;
                                ctx->fused_nodes[lo_silu] = fsilu;

                                if (params->add_alloc_dep) {
                                    params->add_alloc_dep(params->user_data, raw_mm, lo_silu);
                                    params->add_alloc_dep(params->user_data, raw_mm, n0);
                                }
                            }
                        }
                    }
                    ctx->fused_nodes[n0] = fused;
                    if (params->add_alloc_dep) {
                        params->add_alloc_dep(params->user_data, fused.w_node, n0);
                    }
                    continue;
                }
            }
        }

        // Pattern 6: ARGSORT whose sole consumer is a 0-offset VIEW reading only top-K (K <= 32)
        // => exact vectorized ReduceMax/ReduceMin top-K (22x faster than full scalar heapsort!).
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_ARGSORT &&
            n0->type == GGML_TYPE_I32 && n0->src[0] != nullptr &&
            n0->src[0]->type == GGML_TYPE_F32 &&
            n0->src[0]->ne[0] <= 1024 &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            refcount[n0] == 1) {
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            if (n1 != nullptr && n1->op == GGML_OP_VIEW && n1->src[0] == n0 &&
                n1->ne[0] > 0 && n1->ne[0] <= 32 &&
                ggml_get_op_params_i32(n1, 0) == 0 &&
                n1->ne[1] == n0->ne[1] && n1->ne[2] == n0->ne[2] && n1->ne[3] == n0->ne[3]) {
                AscendRCContext::FusedAddRmsInfo info;
                info.top_k_sort = static_cast<int>(n1->ne[0]);
                ctx->fused_nodes[n0] = info;
                continue;
            }
        }

        // Pattern 5: Consecutive decode Q4_0 MUL_MAT sharing the exact same src[1] (QKV n=3, Gate+Up n=2)
        // => single asckit_quant_gemv_q4_i4nz_multi launch (quantizes A into L1 ONCE!).
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_MUL_MAT &&
            n0->src[0] != nullptr && n0->src[0]->type == GGML_TYPE_Q4_0 &&
            n0->src[1] != nullptr && n0->src[1]->type == GGML_TYPE_F32 &&
            n0->src[1]->ne[1] == 1 && n0->src[1]->ne[2] == 1 && n0->src[1]->ne[3] == 1 &&
            (n0->src[0]->ne[0] % 1024) == 0 && n0->src[0]->ne[0] <= 8192 &&
            (n0->src[0]->ne[1] % 128) == 0 &&
            refcount[n0] >= 1) {
            const uint8_t * dummy_qs = nullptr;
            const aclFloat16 * dummy_sc = nullptr;
            int64_t dr = 0, dc = 0;
            if (get_q4_0_nz128_ptrs(n0->src[0], &dummy_qs, &dummy_sc, &dr, &dc)) {
                ggml_tensor * group[4] = { n0, nullptr, nullptr, nullptr };
                int gcnt = 1;
                const ggml_tensor * shared_a = n0->src[1];
                int scan = i + 1;
                while (gcnt < 4 && scan < cgraph->n_nodes) {
                    ggml_tensor * nk = cgraph->nodes[scan];
                    if (nk == nullptr) break;
                    // Skip zero-cost metadata view ops separating Q/K/V projections.
                    if (nk->op == GGML_OP_RESHAPE || nk->op == GGML_OP_VIEW || nk->op == GGML_OP_NONE) {
                        ++scan;
                        continue;
                    }
                    if (nk->op != GGML_OP_MUL_MAT ||
                        nk->src[1] != shared_a ||
                        nk->src[0] == nullptr || nk->src[0]->type != GGML_TYPE_Q4_0 ||
                        nk->src[0]->ne[0] != n0->src[0]->ne[0] ||
                        (nk->src[0]->ne[1] % 128) != 0 ||
                        !get_q4_0_nz128_ptrs(nk->src[0], &dummy_qs, &dummy_sc, &dr, &dc) ||
                        refcount[nk] < 1) {
                        break;
                    }
                    group[gcnt++] = nk;
                    ++scan;
                }
                if (gcnt >= 2) {
                    ggml_tensor * last = group[gcnt - 1];
                    AscendRCContext::FusedAddRmsInfo skip;
                    skip.skip_node = true;
                    for (int g = 0; g < gcnt - 1; ++g) {
                        ctx->fused_nodes[group[g]] = skip;
                    }
                    AscendRCContext::FusedAddRmsInfo fused;
                    fused.n_multi_mm = gcnt;
                    for (int g = 0; g < gcnt; ++g) {
                        fused.multi_mm[g] = group[g];
                    }
                    ctx->fused_nodes[last] = fused;
                    if (params->add_alloc_dep) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(shared_a), last);
                        for (int g = 0; g < gcnt - 1; ++g) {
                            params->add_alloc_dep(params->user_data, group[g], last);
                        }
                    }
                    continue;
                }
            }
        }

        // Pattern 8b: SCALE(x, s) -> UNARY(SILU|SIGMOID) (e.g. Qwen4 hc_head_mix)
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_SCALE &&
            is_f32_contig(n0) && n0->src[0] != nullptr && is_f32_contig(n0->src[0]) &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            refcount[n0] == 1) {
            float pre_s = 0.0f;
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            if (get_pure_scale(n0, &pre_s) && pre_s != 0.0f &&
                n1 != nullptr && n1->op == GGML_OP_UNARY && n1->src[0] == n0 &&
                is_f32_contig(n1) && ctx->fused_nodes.count(n1) == 0) {
                const ggml_unary_op uop = ggml_get_unary_op(n1);
                if (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) {
                    AscendRCContext::FusedAddRmsInfo skip;
                    skip.skip_node = true;
                    ctx->fused_nodes[n0] = skip;

                    AscendRCContext::FusedAddRmsInfo fs;
                    fs.is_scale_silu = true;
                    fs.act_op        = (uop == GGML_UNARY_OP_SILU) ? 2 /*SILU*/ : 5 /*SIGMOID*/;
                    fs.w_node        = n0->src[0];
                    fs.src_byte_off  = 0;
                    fs.pre_scale     = pre_s;
                    ctx->fused_nodes[n1] = fs;
                    if (params->add_alloc_dep) {
                        params->add_alloc_dep(params->user_data, n0->src[0], n1);
                    }
                    i += 1;
                    continue;
                }
            }
        }

        // Pattern 10: ADD(x, bias) -> UNARY(SOFTPLUS|SIGMOID|SILU) -> MUL(s)
        // (e.g. Qwen4 GDN decay gate: softplus(alpha + ssm_dt) * ssm_a — 3 ops -> 1 op!)
        if (i + 2 < cgraph->n_nodes &&
            n0->op == GGML_OP_ADD &&
            is_f32_contig(n0) &&
            is_f32_contig(n0->src[0]) && is_f32_contig(n0->src[1]) &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            refcount[n0] == 1) {
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            ggml_tensor * n2 = cgraph->nodes[i + 2];
            if (n1 != nullptr && n1->op == GGML_OP_UNARY && n1->src[0] == n0 &&
                is_f32_contig(n1) && !(n1->flags & GGML_TENSOR_FLAG_OUTPUT) && refcount[n1] == 1 &&
                n2 != nullptr && n2->op == GGML_OP_MUL && is_f32_contig(n2) &&
                (n2->src[0] == n1 || n2->src[1] == n1)) {
                const ggml_unary_op uop = ggml_get_unary_op(n1);
                if (uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) {
                    ggml_tensor * g_in = n0->src[0];
                    ggml_tensor * b_in = n0->src[1];
                    if (ggml_nelements(g_in) < ggml_nelements(b_in)) std::swap(g_in, b_in);
                    ggml_tensor * m_in = (n2->src[0] == n1) ? n2->src[1] : n2->src[0];
                    const int64_t cols = g_in->ne[0];
                    const int64_t rows = ggml_nrows(g_in);
                    const bool bias_ok = is_same_shape(g_in, b_in) ||
                        (b_in->ne[0] == cols && b_in->ne[1] == 1 && b_in->ne[2] == 1 && b_in->ne[3] == 1);
                    const bool mul_bcast_ok = is_f32_contig(m_in) &&
                        m_in->ne[0] == cols && m_in->ne[1] == 1 && m_in->ne[2] == 1 && m_in->ne[3] == 1;
                    const bool mul_same_ok = is_f32_contig(m_in) && is_same_shape(g_in, m_in);
                    if (cols > 0 && rows > 0 && is_same_shape(g_in, n2) &&
                        bias_ok && (mul_bcast_ok || mul_same_ok) &&
                        b_in->ne[0] == cols && b_in->ne[1] == 1 && b_in->ne[2] == 1 && b_in->ne[3] == 1) {
                        AscendRCContext::FusedAddRmsInfo skip;
                        skip.skip_node = true;
                        ctx->fused_nodes[n0] = skip;
                        ctx->fused_nodes[n1] = skip;

                        AscendRCContext::FusedAddRmsInfo fa;
                        fa.is_act_fused = true;
                        fa.act_op       = (uop == GGML_UNARY_OP_SOFTPLUS) ? 11 :
                                          (uop == GGML_UNARY_OP_SILU) ? 2 : 5;
                        fa.act_flags    = mul_bcast_ok ? 2 : 0;
                        fa.act_rows     = rows;
                        fa.act_cols     = cols;
                        fa.act_gate     = g_in;
                        fa.act_bias     = b_in;
                        fa.act_mul      = m_in;
                        ctx->fused_nodes[n2] = fa;
                        if (params->add_alloc_dep) {
                            params->add_alloc_dep(params->user_data, g_in, n2);
                            params->add_alloc_dep(params->user_data, b_in, n2);
                            params->add_alloc_dep(params->user_data, m_in, n2);
                        }
                        i += 2;
                        continue;
                    }
                }
            }
        }

        // Pattern 9: UNARY(SIGMOID|SILU, g) -> MUL(x, g) [-> ADD(res, mul)]
        // Covers Qwen4 FFN shared_expert_gate (3->1, bcast) and GDN norm_gated (2->1, flat)!
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_UNARY &&
            is_f32_contig(n0) && n0->src[0] != nullptr && is_f32_contig(n0->src[0]) &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            refcount[n0] == 1) {
            const ggml_unary_op uop = ggml_get_unary_op(n0);
            if (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) {
                ggml_tensor * n1 = cgraph->nodes[i + 1];
                if (n1 != nullptr && n1->op == GGML_OP_MUL && is_f32_contig(n1) &&
                    (n1->src[0] == n0 || n1->src[1] == n0) &&
                    ctx->fused_nodes.count(n1) == 0) {
                    ggml_tensor * x = (n1->src[0] == n0) ? n1->src[1] : n1->src[0];
                    if (x != nullptr && is_f32_contig(x) && is_same_shape(x, n1)) {
                        const bool flat_ok = is_same_shape(n0, x);
                        const bool bcast_ok = (n0->ne[0] == 1 && n0->ne[1] == x->ne[1] &&
                                               n0->ne[2] == x->ne[2] && n0->ne[3] == x->ne[3] &&
                                               x->ne[0] > 1);
                        if (flat_ok || bcast_ok) {
                            ggml_tensor * last = n1;
                            ggml_tensor * res  = nullptr;
                            if (i + 2 < cgraph->n_nodes &&
                                !(n1->flags & GGML_TENSOR_FLAG_OUTPUT) && refcount[n1] == 1) {
                                ggml_tensor * n2 = cgraph->nodes[i + 2];
                                if (n2 != nullptr && n2->op == GGML_OP_ADD && is_f32_contig(n2) &&
                                    is_same_shape(n2, n1) &&
                                    (n2->src[0] == n1 || n2->src[1] == n1)) {
                                    ggml_tensor * r = (n2->src[0] == n1) ? n2->src[1] : n2->src[0];
                                    if (r != nullptr && is_f32_contig(r) && is_same_shape(r, n1)) {
                                        res  = r;
                                        last = n2;
                                    }
                                }
                            }
                            AscendRCContext::FusedAddRmsInfo skip;
                            skip.skip_node = true;
                            ctx->fused_nodes[n0] = skip;
                            if (res != nullptr) ctx->fused_nodes[n1] = skip;

                            AscendRCContext::FusedAddRmsInfo fa;
                            fa.is_act_fused = true;
                            fa.act_op       = (uop == GGML_UNARY_OP_SILU) ? 2 : 5;
                            fa.act_flags    = bcast_ok ? 1 : 0;
                            fa.act_rows     = bcast_ok ? ggml_nrows(x) : 1;
                            fa.act_cols     = bcast_ok ? x->ne[0] : ggml_nelements(x);
                            fa.act_gate     = n0->src[0];
                            fa.act_mul      = x;
                            fa.act_res      = res;
                            ctx->fused_nodes[last] = fa;
                            if (params->add_alloc_dep) {
                                params->add_alloc_dep(params->user_data, n0->src[0], last);
                                params->add_alloc_dep(params->user_data, x, last);
                                if (res != nullptr) params->add_alloc_dep(params->user_data, res, last);
                            }
                            i += (res != nullptr) ? 2 : 1;
                            continue;
                        }
                    }
                }
            }
        }

        // Pattern 1 & 2: ADD -> RMS_NORM (-> MUL)
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_ADD &&
            is_f32_contig(n0) &&
            is_f32_contig(n0->src[0]) && is_f32_contig(n0->src[1]) &&
            is_same_shape(n0->src[0], n0->src[1]) &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            if (n1 != nullptr && n1->op == GGML_OP_RMS_NORM &&
                n1->src[0] == n0 && is_f32_contig(n1) &&
                !(n1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const int64_t cols = n0->ne[0];
                // Keep n0 inputs alive until the fused node finishes.
                if (i + 2 < cgraph->n_nodes) {
                    ggml_tensor * n2 = cgraph->nodes[i + 2];
                    if (n2 != nullptr && n2->op == GGML_OP_MUL &&
                        refcount[n1] == 1 && is_f32_contig(n2) &&
                        ((n2->src[0] == n1 && is_norm_weight(n2->src[1], cols, 1, ggml_nrows(n0))) ||
                         (n2->src[1] == n1 && is_norm_weight(n2->src[0], cols, 1, ggml_nrows(n0))))) {
                        // Pattern 1: ADD + RMS_NORM + MUL(w)
                        AscendRCContext::FusedAddRmsInfo skip;
                        skip.skip_node = true;
                        ctx->fused_nodes[n0] = skip;
                        ctx->fused_nodes[n1] = skip;

                        AscendRCContext::FusedAddRmsInfo fused;
                        fused.add_node  = n0;
                        fused.norm_node = n1;
                        ctx->fused_nodes[n2] = fused;

                        if (params->add_alloc_dep) {
                            params->add_alloc_dep(params->user_data, n0->src[0], n2);
                            params->add_alloc_dep(params->user_data, n0->src[1], n2);
                            params->add_alloc_dep(params->user_data, n0, n2);
                        }
                        i += 2;
                        continue;
                    }
                }
                // Pattern 2: ADD + RMS_NORM (no weight mul immediately after)
                AscendRCContext::FusedAddRmsInfo skip;
                skip.skip_node = true;
                ctx->fused_nodes[n0] = skip;

                AscendRCContext::FusedAddRmsInfo fused;
                fused.add_node  = n0;
                fused.norm_node = n1;
                ctx->fused_nodes[n1] = fused;

                if (params->add_alloc_dep) {
                    params->add_alloc_dep(params->user_data, n0->src[0], n1);
                    params->add_alloc_dep(params->user_data, n0->src[1], n1);
                    params->add_alloc_dep(params->user_data, n0, n1);
                }
                i += 1;
                continue;
            }
        }

        // Pattern 3 & 4: RMS_NORM -> MUL(w) (-> ROPE for Qwen3 QK-norm + RoPE!)
        if (i + 1 < cgraph->n_nodes &&
            n0->op == GGML_OP_RMS_NORM &&
            is_f32_contig(n0) && is_f32_contig(n0->src[0]) &&
            !(n0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            refcount[n0] == 1) {
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            const int64_t cols = n0->ne[0];
            if (n1 != nullptr && n1->op == GGML_OP_MUL && is_f32_contig(n1) &&
                ((n1->src[0] == n0 && is_norm_weight(n1->src[1], cols, n0->ne[1], ggml_nrows(n0))) ||
                 (n1->src[1] == n0 && is_norm_weight(n1->src[0], cols, n0->ne[1], ggml_nrows(n0))))) {
                ggml_tensor * w = (n1->src[0] == n0) ? n1->src[1] : n1->src[0];
                // Pattern 4: RMS_NORM -> MUL(w) -> ROPE (head_dim=128, NeoX, no freq_factors)
                if (w->ne[1] == 1 && i + 2 < cgraph->n_nodes &&
                    !(n1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    refcount[n1] == 1 &&
                    cols == 128 && n0->ne[1] <= 255 && n0->ne[2] <= 4096 && n0->ne[3] == 1) {
                    ggml_tensor * n2 = cgraph->nodes[i + 2];
                    if (n2 != nullptr && n2->op == GGML_OP_ROPE &&
                        n2->src[0] == n1 && n2->src[1] != nullptr && n2->src[1]->type == GGML_TYPE_I32 &&
                        n2->src[2] == nullptr && is_f32_contig(n2)) {
                        const int32_t * ip = reinterpret_cast<const int32_t *>(n2->op_params);
                        const float   * fp = reinterpret_cast<const float *>(n2->op_params);
                        const int32_t n_dims     = ip[1];
                        const int32_t mode       = ip[2];
                        const float freq_scale   = fp[6];
                        const float ext_factor   = fp[7];
                        const float attn_factor  = fp[8];
                        if (n_dims == 128 && mode == GGML_ROPE_TYPE_NEOX &&
                            freq_scale == 1.0f && ext_factor == 0.0f && attn_factor == 1.0f) {
                            AscendRCContext::FusedAddRmsInfo skip;
                            skip.skip_node = true;
                            ctx->fused_nodes[n0] = skip;
                            ctx->fused_nodes[n1] = skip;

                            AscendRCContext::FusedAddRmsInfo fused;
                            fused.norm_node   = n0;
                            fused.w_node      = w;
                            fused.is_rms_rope = true;
                            ctx->fused_nodes[n2] = fused;

                            if (params->add_alloc_dep) {
                                params->add_alloc_dep(params->user_data, n0->src[0], n2);
                                params->add_alloc_dep(params->user_data, w, n2);
                                params->add_alloc_dep(params->user_data, n2->src[1], n2);
                            }
                            i += 2;
                            continue;
                        }
                    }
                }
                AscendRCContext::FusedAddRmsInfo skip;
                skip.skip_node = true;
                ctx->fused_nodes[n0] = skip;

                AscendRCContext::FusedAddRmsInfo fused;
                fused.add_node  = nullptr;
                fused.norm_node = n0;
                fused.w_rows    = static_cast<int>(w->ne[1]);
                ctx->fused_nodes[n1] = fused;

                if (params->add_alloc_dep) {
                    params->add_alloc_dep(params->user_data, n0->src[0], n1);
                }
                i += 1;
                continue;
            }
        }
    }
}

}  // namespace ggml_ascendrc
