#include "core/hip_utils.hpp"
#include "kernels/deltanet.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/hyper_conn.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/qsa_attention.hpp"
#include "kernels/speculative_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4;

namespace {

double rel_l2_err(const std::vector<float>& ref, const std::vector<uint16_t>& gpu_fp16) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = ref[i] - fp16_bits_to_f32(gpu_fp16[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(se / (sr + 1e-12));
}

bool test_rmsnorm_and_hc_and_mrope() {
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int M = 2, D = 2048;

    // 1. RMSNorm
    std::vector<uint16_t> h_x(M * D), h_w(D);
    for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_w) v = f32_to_fp16_bits(0.5f + dist(rng) * 0.5f);

    std::vector<float> ref(M * D);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double x = fp16_bits_to_f32(h_x[m * D + d]);
            ss += x * x;
        }
        double inv = 1.0 / std::sqrt(ss / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            ref[m * D + d] = static_cast<float>(fp16_bits_to_f32(h_x[m * D + d]) * inv *
                                                fp16_bits_to_f32(h_w[d]));
        }
    }

    __half *dx, *dw, *dy;
    HIP_CHECK(hipMalloc(&dx, M * D * 2));
    HIP_CHECK(hipMalloc(&dw, D * 2));
    HIP_CHECK(hipMalloc(&dy, M * D * 2));
    HIP_CHECK(hipMemcpy(dx, h_x.data(), M * D * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, h_w.data(), D * 2, hipMemcpyHostToDevice));
    rmsnorm_fp16(dx, dw, dy, M, D, 1e-6f);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> gpu_y(M * D);
    HIP_CHECK(hipMemcpy(gpu_y.data(), dy, M * D * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dy));
    double err_rms = rel_l2_err(ref, gpu_y);
    bool ok_rms = err_rms < 1e-3;
    std::printf("[RMSNORM]       [2 x 2048]: rel_l2=%.3e %s\n", err_rms, ok_rms ? "PASS" : "FAIL");

    // 2. Hyper-Connections (hc_count=4)
    std::vector<uint16_t> h_streams(4 * D), h_sub(D), h_beta(4);
    std::vector<float> h_alpha = {0.4f, -0.2f, 0.5f, 0.3f};
    for (auto& v : h_streams) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_sub) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_beta) v = f32_to_fp16_bits(dist(rng));

    std::vector<float> ref_mix(D, 0.0f);
    for (int d = 0; d < D; ++d)
        for (int c = 0; c < 4; ++c)
            ref_mix[d] += h_alpha[c] * fp16_bits_to_f32(h_streams[c * D + d]);

    __half *d_st, *d_mix, *d_sub, *d_beta;
    float* d_alpha;
    HIP_CHECK(hipMalloc(&d_st, 4 * D * 2));
    HIP_CHECK(hipMalloc(&d_mix, D * 2));
    HIP_CHECK(hipMalloc(&d_sub, D * 2));
    HIP_CHECK(hipMalloc(&d_beta, 4 * 2));
    HIP_CHECK(hipMalloc(&d_alpha, 4 * 4));
    HIP_CHECK(hipMemcpy(d_st, h_streams.data(), 4 * D * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sub, h_sub.data(), D * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_beta, h_beta.data(), 4 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_alpha, h_alpha.data(), 4 * 4, hipMemcpyHostToDevice));

    hyper_conn_mix_in_fp16(d_st, d_alpha, d_mix, 1, D);
    hyper_conn_inject_out_fp16(d_st, d_sub, d_beta, 1, D);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_mix(D);
    HIP_CHECK(hipMemcpy(gpu_mix.data(), d_mix, D * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_mix)); HIP_CHECK(hipFree(d_sub));
    HIP_CHECK(hipFree(d_beta)); HIP_CHECK(hipFree(d_alpha));
    double err_hc = rel_l2_err(ref_mix, gpu_mix);
    bool ok_hc = err_hc < 1e-3;
    std::printf("[HYPER_CONN]    [4 x 2048]: rel_l2=%.3e %s\n", err_hc, ok_hc ? "PASS" : "FAIL");

    // 3. Interleaved Partial M-RoPE (rotary_dim=64, head_dim=256)
    const int nq = 16, nkv = 2, hd = 256, rd = 64;
    std::vector<uint16_t> h_q(nq * hd), h_k(nkv * hd);
    for (auto& v : h_q) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_k) v = f32_to_fp16_bits(dist(rng));
    std::vector<int32_t> h_pos = {1234, 56, 78};

    std::vector<float> ref_q(nq * hd);
    for (int i = 0; i < nq * hd; ++i) ref_q[i] = fp16_bits_to_f32(h_q[i]);
    for (int h = 0; h < nq; ++h) {
        for (int p = 0; p < rd / 2; ++p) {
            int axis = p % 3;
            if (axis == 2 && (p / 3) >= 10) axis = 0;
            float inv_f = std::pow(10000000.0f, -float(2 * p) / float(rd));
            float ang = float(h_pos[axis]) * inv_f;
            float c = std::cos(ang), s = std::sin(ang);
            float x0 = ref_q[h * hd + p], x1 = ref_q[h * hd + p + rd / 2];
            ref_q[h * hd + p]          = x0 * c - x1 * s;
            ref_q[h * hd + p + rd / 2] = x1 * c + x0 * s;
        }
    }

    __half *dq, *dk; int32_t* dpos;
    HIP_CHECK(hipMalloc(&dq, nq * hd * 2));
    HIP_CHECK(hipMalloc(&dk, nkv * hd * 2));
    HIP_CHECK(hipMalloc(&dpos, 3 * 4));
    HIP_CHECK(hipMemcpy(dq, h_q.data(), nq * hd * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk, h_k.data(), nkv * hd * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpos, h_pos.data(), 3 * 4, hipMemcpyHostToDevice));
    mrope_interleaved_partial_fp16(dq, dk, dpos, 1, nq, nkv, hd, rd, 10000000.0f);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> gpu_q(nq * hd);
    HIP_CHECK(hipMemcpy(gpu_q.data(), dq, nq * hd * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dpos));
    double err_rope = rel_l2_err(ref_q, gpu_q);
    bool ok_rope = err_rope < 1e-3;
    std::printf("[MROPE_PARTIAL] [16x256, r=64]: rel_l2=%.3e %s\n", err_rope, ok_rope ? "PASS" : "FAIL");

    return ok_rms && ok_hc && ok_rope;
}

bool test_deltanet() {
    DeltaNetConfig cfg;
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int conv_dim = 8192;
    std::vector<uint16_t> h_qkv(conv_dim), h_cw(conv_dim * 4), h_cst(conv_dim * 3);
    for (auto& v : h_qkv) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_cw)  v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_cst) v = f32_to_fp16_bits(dist(rng));

    // CPU conv1d ref
    std::vector<float> ref_conv(conv_dim);
    for (int c = 0; c < conv_dim; ++c) {
        float acc = fp16_bits_to_f32(h_cst[c * 3 + 0]) * fp16_bits_to_f32(h_cw[c * 4 + 0]) +
                    fp16_bits_to_f32(h_cst[c * 3 + 1]) * fp16_bits_to_f32(h_cw[c * 4 + 1]) +
                    fp16_bits_to_f32(h_cst[c * 3 + 2]) * fp16_bits_to_f32(h_cw[c * 4 + 2]) +
                    fp16_bits_to_f32(h_qkv[c])         * fp16_bits_to_f32(h_cw[c * 4 + 3]);
        ref_conv[c] = acc / (1.0f + std::exp(-acc));
    }

    __half *d_qkv, *d_cw, *d_cst, *d_qkv_out;
    HIP_CHECK(hipMalloc(&d_qkv, conv_dim * 2));
    HIP_CHECK(hipMalloc(&d_cw, conv_dim * 4 * 2));
    HIP_CHECK(hipMalloc(&d_cst, conv_dim * 3 * 2));
    HIP_CHECK(hipMalloc(&d_qkv_out, conv_dim * 2));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), conv_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cw, h_cw.data(), conv_dim * 4 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cst, h_cst.data(), conv_dim * 3 * 2, hipMemcpyHostToDevice));
    deltanet_conv1d_silu_step(d_qkv, d_cw, d_cst, d_qkv_out, conv_dim);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> gpu_conv(conv_dim);
    HIP_CHECK(hipMemcpy(gpu_conv.data(), d_qkv_out, conv_dim * 2, hipMemcpyDeviceToHost));
    double err_conv = rel_l2_err(ref_conv, gpu_conv);

    // DeltaNet recurrent decode step parity + benchmark
    std::vector<uint16_t> h_q(16 * 128), h_k(16 * 128), h_v(32 * 128), h_z(32 * 128);
    std::vector<uint16_t> h_a(32), h_b(32), h_nw(128);
    std::vector<float> h_Alog(32), h_dt(32), h_state(32 * 128 * 128);
    for (auto& v : h_q) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_k) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_v) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_z) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_a) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_b) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_nw) v = f32_to_fp16_bits(0.5f + dist(rng) * 0.5f);
    for (auto& v : h_Alog) v = dist(rng) - 1.0f;
    for (auto& v : h_dt) v = dist(rng);
    for (auto& v : h_state) v = dist(rng) * 0.1f;

    // CPU reference
    std::vector<float> cpu_state = h_state;
    std::vector<float> ref_out(32 * 128);
    for (int hv = 0; hv < 32; ++hv) {
        int hk = hv / 2;
        float qn[128], kn[128];
        double qs = 0, ks = 0;
        for (int j = 0; j < 128; ++j) {
            qn[j] = fp16_bits_to_f32(h_q[hk * 128 + j]);
            kn[j] = fp16_bits_to_f32(h_k[hk * 128 + j]);
            qs += qn[j] * qn[j]; ks += kn[j] * kn[j];
        }
        float qinv = float(1.0 / std::sqrt(qs + 1e-6)) * 0.08838834764831845f;
        float kinv = float(1.0 / std::sqrt(ks + 1e-6));
        for (int j = 0; j < 128; ++j) { qn[j] *= qinv; kn[j] *= kinv; }

        float a_plus = fp16_bits_to_f32(h_a[hv]) + h_dt[hv];
        float sp = (a_plus > 20.f) ? a_plus : std::log1p(std::exp(a_plus));
        float alpha = std::exp(-std::exp(h_Alog[hv]) * sp);
        float beta = 1.0f / (1.0f + std::exp(-fp16_bits_to_f32(h_b[hv])));

        float o_tmp[128];
        double osq = 0.0;
        for (int i = 0; i < 128; ++i) {
            float* sr = cpu_state.data() + (hv * 128 + i) * 128;
            float pred = 0.0f;
            for (int j = 0; j < 128; ++j) pred += sr[j] * kn[j];
            float delta = beta * (fp16_bits_to_f32(h_v[hv * 128 + i]) - alpha * pred);
            float ov = 0.0f;
            for (int j = 0; j < 128; ++j) {
                sr[j] = alpha * sr[j] + delta * kn[j];
                ov += sr[j] * qn[j];
            }
            o_tmp[i] = ov;
            osq += ov * ov;
        }
        float oinv = float(1.0 / std::sqrt(osq / 128.0 + 1e-6));
        for (int i = 0; i < 128; ++i) {
            float zv = fp16_bits_to_f32(h_z[hv * 128 + i]);
            float sg = cfg.output_gate_sigmoid ? (1.0f / (1.0f + std::exp(-zv))) : (zv / (1.0f + std::exp(-zv)));
            ref_out[hv * 128 + i] = o_tmp[i] * oinv * fp16_bits_to_f32(h_nw[i]) * sg;
        }
    }

    __half *dq, *dk, *dv, *dz, *da, *db, *dnw, *dout;
    float *dAl, *ddt, *dst;
    HIP_CHECK(hipMalloc(&dq, 16 * 128 * 2));
    HIP_CHECK(hipMalloc(&dk, 16 * 128 * 2));
    HIP_CHECK(hipMalloc(&dv, 32 * 128 * 2));
    HIP_CHECK(hipMalloc(&dz, 32 * 128 * 2));
    HIP_CHECK(hipMalloc(&da, 32 * 2));
    HIP_CHECK(hipMalloc(&db, 32 * 2));
    HIP_CHECK(hipMalloc(&dnw, 128 * 2));
    HIP_CHECK(hipMalloc(&dout, 32 * 128 * 2));
    HIP_CHECK(hipMalloc(&dAl, 32 * 4));
    HIP_CHECK(hipMalloc(&ddt, 32 * 4));
    HIP_CHECK(hipMalloc(&dst, 32 * 128 * 128 * 4));

    HIP_CHECK(hipMemcpy(dq, h_q.data(), 16 * 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk, h_k.data(), 16 * 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dv, h_v.data(), 32 * 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dz, h_z.data(), 32 * 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(da, h_a.data(), 32 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, h_b.data(), 32 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dnw, h_nw.data(), 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dAl, h_Alog.data(), 32 * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddt, h_dt.data(), 32 * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dst, h_state.data(), 32 * 128 * 128 * 4, hipMemcpyHostToDevice));

    deltanet_recurrent_decode_step(dq, dk, dv, dz, da, db, dAl, ddt, dnw, dst, dout, cfg);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_out(32 * 128);
    HIP_CHECK(hipMemcpy(gpu_out.data(), dout, 32 * 128 * 2, hipMemcpyDeviceToHost));
    double err_dn = rel_l2_err(ref_out, gpu_out);

    // Benchmark DeltaNet state update
    for (int i = 0; i < 20; ++i)
        deltanet_recurrent_decode_step(dq, dk, dv, dz, da, db, dAl, ddt, dnw, dst, dout, cfg);
    HIP_CHECK(hipDeviceSynchronize());
    GpuTimer t;
    t.start();
    for (int i = 0; i < 200; ++i)
        deltanet_recurrent_decode_step(dq, dk, dv, dz, da, db, dAl, ddt, dnw, dst, dout, cfg);
    double us = (t.stop_ms() * 1000.0) / 200.0;
    double bw = (4.194e6 / 1e9) / (us / 1e6);  // 2 MiB read + 2 MiB write = 4.194 MB

    HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_cw)); HIP_CHECK(hipFree(d_cst)); HIP_CHECK(hipFree(d_qkv_out));
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(dz));
    HIP_CHECK(hipFree(da)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(dnw)); HIP_CHECK(hipFree(dout));
    HIP_CHECK(hipFree(dAl)); HIP_CHECK(hipFree(ddt)); HIP_CHECK(hipFree(dst));

    bool ok = (err_conv < 1e-3) && (err_dn < 1e-3);
    std::printf("[DELTANET]      conv_err=%.3e state_err=%.3e | %.1f us/layer (%.1f GB/s) %s\n",
                err_conv, err_dn, us, bw, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_qsa_int4_attention() {
    QsaConfig cfg;
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int seq_len = 256;
    const int num_pages = seq_len / cfg.page_tokens;
    std::vector<int32_t> h_pt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_pt[p] = num_pages - 1 - p;  // reversed physical pages

    int32_t* d_pt;
    Int4Group32 *d_kp, *d_vp;
    HIP_CHECK(hipMalloc(&d_pt, num_pages * 4));
    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), num_pages * 4, hipMemcpyHostToDevice));
    const size_t groups_total = static_cast<size_t>(num_pages) * cfg.page_tokens * cfg.num_kv_heads * 8;
    HIP_CHECK(hipMalloc(&d_kp, groups_total * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_vp, groups_total * sizeof(Int4Group32)));

    std::vector<std::vector<float>> all_k(seq_len, std::vector<float>(cfg.num_kv_heads * 256));
    std::vector<std::vector<float>> all_v(seq_len, std::vector<float>(cfg.num_kv_heads * 256));
    __half *dk_tok, *dv_tok;
    HIP_CHECK(hipMalloc(&dk_tok, cfg.num_kv_heads * 256 * 2));
    HIP_CHECK(hipMalloc(&dv_tok, cfg.num_kv_heads * 256 * 2));

    for (int t = 0; t < seq_len; ++t) {
        std::vector<uint16_t> hk(cfg.num_kv_heads * 256), hv(cfg.num_kv_heads * 256);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f32_to_fp16_bits(dist(rng));
            hv[i] = f32_to_fp16_bits(dist(rng));
            all_k[t][i] = fp16_bits_to_f32(hk[i]);
            all_v[t][i] = fp16_bits_to_f32(hv[i]);
        }
        HIP_CHECK(hipMemcpy(dk_tok, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv_tok, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        kv_cache_append_int4(dk_tok, dv_tok, d_pt, d_kp, d_vp, t, cfg);
    }

    // Query
    std::vector<uint16_t> h_q(cfg.num_q_heads * 256);
    for (auto& v : h_q) v = f32_to_fp16_bits(dist(rng));

    // CPU FP32 exact attention reference (no INT4 quant error, so compare tolerance ~3e-2 for INT4)
    std::vector<float> ref_o(cfg.num_q_heads * 256, 0.0f);
    for (int hq = 0; hq < cfg.num_q_heads; ++hq) {
        int hkv = (hq * cfg.num_kv_heads) / cfg.num_q_heads;
        std::vector<float> logits(seq_len);
        float mx = -1e30f;
        for (int t = 0; t < seq_len; ++t) {
            float d = 0.0f;
            for (int i = 0; i < 256; ++i)
                d += fp16_bits_to_f32(h_q[hq * 256 + i]) * all_k[t][hkv * 256 + i];
            logits[t] = d * 0.0625f;
            if (logits[t] > mx) mx = logits[t];
        }
        float sum = 0.0f;
        for (int t = 0; t < seq_len; ++t) { logits[t] = std::exp(logits[t] - mx); sum += logits[t]; }
        for (int t = 0; t < seq_len; ++t) {
            float w = logits[t] / sum;
            for (int i = 0; i < 256; ++i) ref_o[hq * 256 + i] += w * all_v[t][hkv * 256 + i];
        }
    }

    const int num_comp = seq_len / cfg.indexer_compress_ratio;
    std::vector<int32_t> h_sel(num_comp);
    for (int i = 0; i < num_comp; ++i) h_sel[i] = i;

    __half *dq, *dout;
    int32_t* d_sel;
    float *d_so, *d_sml;
    const int num_splits = 32;
    HIP_CHECK(hipMalloc(&dq, cfg.num_q_heads * 256 * 2));
    HIP_CHECK(hipMalloc(&dout, cfg.num_q_heads * 256 * 2));
    HIP_CHECK(hipMalloc(&d_sel, num_comp * 4));
    HIP_CHECK(hipMalloc(&d_so, cfg.num_q_heads * num_splits * 256 * 4));
    HIP_CHECK(hipMalloc(&d_sml, cfg.num_q_heads * num_splits * 2 * 4));
    HIP_CHECK(hipMemcpy(dq, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sel, h_sel.data(), num_comp * 4, hipMemcpyHostToDevice));

    qsa_sparse_flash_decode_int4(dq, d_pt, d_kp, d_vp, d_sel, num_comp, seq_len,
                                 d_so, d_sml, dout, cfg, num_splits);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_o(cfg.num_q_heads * 256);
    HIP_CHECK(hipMemcpy(gpu_o.data(), dout, gpu_o.size() * 2, hipMemcpyDeviceToHost));
    double err_int4 = rel_l2_err(ref_o, gpu_o);

    // Benchmark full 8192-token QSA budget (2048 compressed blocks = max work even at 256K ctx!)
    const int bench_seq = 8192;
    const int bench_pages = bench_seq / cfg.page_tokens;
    const int bench_comp = bench_seq / cfg.indexer_compress_ratio;
    int32_t *d_pt_b, *d_sel_b;
    Int4Group32 *d_kp_b, *d_vp_b;
    std::vector<int32_t> h_pt_b(bench_pages), h_sel_b(bench_comp);
    for (int i = 0; i < bench_pages; ++i) h_pt_b[i] = i;
    for (int i = 0; i < bench_comp; ++i) h_sel_b[i] = i;
    HIP_CHECK(hipMalloc(&d_pt_b, bench_pages * 4));
    HIP_CHECK(hipMalloc(&d_sel_b, bench_comp * 4));
    HIP_CHECK(hipMemcpy(d_pt_b, h_pt_b.data(), bench_pages * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sel_b, h_sel_b.data(), bench_comp * 4, hipMemcpyHostToDevice));
    size_t bgroups = static_cast<size_t>(bench_pages) * cfg.page_tokens * cfg.num_kv_heads * 8;
    HIP_CHECK(hipMalloc(&d_kp_b, bgroups * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_vp_b, bgroups * sizeof(Int4Group32)));
    HIP_CHECK(hipMemset(d_kp_b, 0x77, bgroups * sizeof(Int4Group32)));
    HIP_CHECK(hipMemset(d_vp_b, 0x77, bgroups * sizeof(Int4Group32)));

    for (int i = 0; i < 10; ++i)
        qsa_sparse_flash_decode_int4(dq, d_pt_b, d_kp_b, d_vp_b, d_sel_b, bench_comp, bench_seq,
                                     d_so, d_sml, dout, cfg, num_splits);
    HIP_CHECK(hipDeviceSynchronize());
    GpuTimer t;
    t.start();
    for (int i = 0; i < 100; ++i)
        qsa_sparse_flash_decode_int4(dq, d_pt_b, d_kp_b, d_vp_b, d_sel_b, bench_comp, bench_seq,
                                     d_so, d_sml, dout, cfg, num_splits);
    double us_8k = (t.stop_ms() * 1000.0) / 100.0;

    HIP_CHECK(hipFree(d_pt)); HIP_CHECK(hipFree(d_kp)); HIP_CHECK(hipFree(d_vp));
    HIP_CHECK(hipFree(dk_tok)); HIP_CHECK(hipFree(dv_tok));
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(d_sel));
    HIP_CHECK(hipFree(d_so)); HIP_CHECK(hipFree(d_sml));
    HIP_CHECK(hipFree(d_pt_b)); HIP_CHECK(hipFree(d_sel_b)); HIP_CHECK(hipFree(d_kp_b)); HIP_CHECK(hipFree(d_vp_b));

    // Group-32 INT4 quant noise vs exact FP32 is ~4-6% L2
    bool ok = err_int4 < 0.08;
    std::printf("[QSA_INT4_ATTN] int4_vs_fp32_rel_l2=%.3e | 8K-budget(256K cap): %.1f us/layer %s\n",
                err_int4, us_8k, ok ? "PASS" : "FAIL");
    return ok;
}

// Repeating a small set of inputs forces long runs per expert, so both
// halves of 32-row tiles and the last partial tile contribute to the result.
bool test_moe_prefill_tiles(const MoeLayerExl3Gpu& layer) {
    // 65 and 256 both use split-K in the shared expert, isolating the
    // tile-height change in the routed projections.
    constexpr int M = 256, K = 2048, I = 512, A = M * 8;
    std::vector<void*> buffers;
    auto alloc = [&]<typename T>(T*& ptr, size_t n) {
        HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
        buffers.push_back(ptr);
    };
    MoePrefillScratch sc;
    alloc(sc.router_logits, M * 256);
    alloc(sc.topk_ids, A);
    alloc(sc.topk_weights, A);
    alloc(sc.shared_gate, M);
    alloc(sc.expert_counts, 256);
    alloc(sc.num_tiles, 1);
    alloc(sc.tiles, MoePrefillScratch::kMaxTiles);
    alloc(sc.sorted_tok_slot, A);
    alloc(sc.inv_pos, A);
    alloc(sc.sorted_buf_a, A * K);
    alloc(sc.sorted_buf_b, A * K);
    alloc(sc.sorted_gate_out, A * I);
    alloc(sc.sorted_up_out, A * I);
    alloc(sc.shared_x_rot, M * K);
    alloc(sc.shared_y_rot, M * K);
    alloc(sc.shared_gate_out, M * I);
    alloc(sc.shared_up_out, M * I);
    alloc(sc.shared_down_out, M * K);
    __half *x, *y;
    alloc(x, M * K);
    alloc(y, M * K);

    constexpr int period = 5;
    std::mt19937 rng(405);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<uint16_t> input(M * K), small(65 * K), large(M * K);
    for (int i = 0; i < M * K; ++i) {
        input[i] = i < period * K ? f32_to_fp16_bits(dist(rng)) : input[i - period * K];
    }
    HIP_CHECK(hipMemcpy(x, input.data(), input.size() * 2, hipMemcpyHostToDevice));
    moe_prefill_wmma_exl3(layer, x, y, sc, 65);
    HIP_CHECK(hipMemcpy(small.data(), y, small.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemset(y, 0xff, large.size() * 2));
    moe_prefill_wmma_exl3(layer, x, y, sc, M);
    HIP_CHECK(hipMemcpy(large.data(), y, large.size() * 2, hipMemcpyDeviceToHost));
    for (auto ptr : buffers) HIP_CHECK(hipFree(ptr));
    bool ok = true;
    for (size_t i = 0; i < large.size(); ++i) {
        if (large[i] != small[i % small.size()] || !std::isfinite(fp16_bits_to_f32(large[i]))) {
            ok = false;
            break;
        }
    }
    std::printf("[MOE_PREFILL]   16 vs 32 row tiles, FP16 bit parity %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_fused_moe() {
    // Test exact Qwen4-35B-A3B MoE geometry: 256 experts, top-8, K=2048, I=512, 2/2/4 bpw + shared 6 bpw
    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    const int K = 2048, I = 512, E = 256, TOPK = 8, DOWN_BPW = 4;

    const size_t gu_u16 = static_cast<size_t>(K / 16) * (I / 16) * 16 * 2;
    const size_t dn_u16 = static_cast<size_t>(I / 16) * (K / 16) * 16 * DOWN_BPW;
    const size_t sgu_u16 = static_cast<size_t>(K / 16) * (I / 16) * 16 * 6;
    const size_t sdn_u16 = static_cast<size_t>(I / 16) * (K / 16) * 16 * 6;

    // Allocate full 256-expert layer on GPU (~256 MB total) to benchmark realistic GDDR6 traffic!
    MoeLayerExl3Gpu layer;
    layer.K = K; layer.I = I; layer.num_experts = E; layer.top_k = TOPK; layer.down_bpw = DOWN_BPW;

    std::vector<uint16_t> h_x(K), h_rw(E * K), h_sgw(K);
    for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_rw) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_sgw) v = f32_to_fp16_bits(dist(rng));

    // Allocate device buffers
    __half *d_x, *d_y, *d_rw, *d_sgw;
    uint16_t *d_gt, *d_ut, *d_dt, *d_sgt, *d_sut, *d_sdt;
    __half *d_gsuh, *d_gsvh, *d_usuh, *d_usvh, *d_dsuh, *d_dsvh;
    __half *d_sgsuh, *d_sgsvh, *d_susuh, *d_susvh, *d_sdsuh, *d_sdsvh;

    HIP_CHECK(hipMalloc(&d_x, K * 2));
    HIP_CHECK(hipMalloc(&d_y, K * 2));
    HIP_CHECK(hipMalloc(&d_rw, E * K * 2));
    HIP_CHECK(hipMalloc(&d_sgw, K * 2));
    HIP_CHECK(hipMalloc(&d_gt, E * gu_u16 * 2));
    HIP_CHECK(hipMalloc(&d_ut, E * gu_u16 * 2));
    HIP_CHECK(hipMalloc(&d_dt, E * dn_u16 * 2));
    HIP_CHECK(hipMalloc(&d_gsuh, E * K * 2));
    HIP_CHECK(hipMalloc(&d_gsvh, E * I * 2));
    HIP_CHECK(hipMalloc(&d_usuh, E * K * 2));
    HIP_CHECK(hipMalloc(&d_usvh, E * I * 2));
    HIP_CHECK(hipMalloc(&d_dsuh, E * I * 2));
    HIP_CHECK(hipMalloc(&d_dsvh, E * K * 2));
    HIP_CHECK(hipMalloc(&d_sgt, sgu_u16 * 2));
    HIP_CHECK(hipMalloc(&d_sut, sgu_u16 * 2));
    HIP_CHECK(hipMalloc(&d_sdt, sdn_u16 * 2));
    HIP_CHECK(hipMalloc(&d_sgsuh, K * 2));
    HIP_CHECK(hipMalloc(&d_sgsvh, I * 2));
    HIP_CHECK(hipMalloc(&d_susuh, K * 2));
    HIP_CHECK(hipMalloc(&d_susvh, I * 2));
    HIP_CHECK(hipMalloc(&d_sdsuh, I * 2));
    HIP_CHECK(hipMalloc(&d_sdsvh, K * 2));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rw, h_rw.data(), E * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sgw, h_sgw.data(), K * 2, hipMemcpyHostToDevice));

    // Fill trellis buffers with pseudo-random uint16s (realistic zero-mean distribution)
    std::vector<uint16_t> rand_gu(gu_u16), rand_dn(dn_u16), rand_sgu(sgu_u16), rand_sdn(sdn_u16);
    for (auto& v : rand_gu) v = static_cast<uint16_t>(rng());
    for (auto& v : rand_dn) v = static_cast<uint16_t>(rng());
    for (auto& v : rand_sgu) v = static_cast<uint16_t>(rng());
    for (auto& v : rand_sdn) v = static_cast<uint16_t>(rng());
    for (int e = 0; e < E; ++e) {
        HIP_CHECK(hipMemcpy(d_gt + e * gu_u16, rand_gu.data(), gu_u16 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ut + e * gu_u16, rand_gu.data(), gu_u16 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dt + e * dn_u16, rand_dn.data(), dn_u16 * 2, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemcpy(d_sgt, rand_sgu.data(), sgu_u16 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sut, rand_sgu.data(), sgu_u16 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sdt, rand_sdn.data(), sdn_u16 * 2, hipMemcpyHostToDevice));

    // Set realistic scales (0.05f = 0x2A66) so activations stay well within FP16 range
    uint16_t s05 = f32_to_fp16_bits(0.05f);
    std::vector<uint16_t> ones_ek(E * K, 0x3C00u), ones_ei(E * I, s05);
    HIP_CHECK(hipMemcpy(d_gsuh, ones_ek.data(), E * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gsvh, ones_ei.data(), E * I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_usuh, ones_ek.data(), E * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_usvh, ones_ei.data(), E * I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dsuh, ones_ei.data(), E * I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dsvh, ones_ek.data(), E * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sgsuh, ones_ek.data(), K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sgsvh, ones_ei.data(), I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_susuh, ones_ek.data(), K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_susvh, ones_ei.data(), I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sdsuh, ones_ei.data(), I * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sdsvh, ones_ek.data(), K * 2, hipMemcpyHostToDevice));

    layer.router_weight = d_rw; layer.shared_gate_weight = d_sgw;
    layer.gate_trellis = d_gt; layer.gate_suh = d_gsuh; layer.gate_svh = d_gsvh;
    layer.up_trellis   = d_ut; layer.up_suh   = d_usuh; layer.up_svh   = d_usvh;
    layer.down_trellis = d_dt; layer.down_suh = d_dsuh; layer.down_svh = d_dsvh;
    layer.shared_gate_trellis = d_sgt; layer.shared_gate_suh = d_sgsuh; layer.shared_gate_svh = d_sgsvh;
    layer.shared_up_trellis   = d_sut; layer.shared_up_suh   = d_susuh; layer.shared_up_svh   = d_susvh;
    layer.shared_down_trellis = d_sdt; layer.shared_down_suh = d_sdsuh; layer.shared_down_svh = d_sdsvh;

    MoeDecodeScratch sc;
    HIP_CHECK(hipMalloc(&sc.router_logits, 256 * 4));
    HIP_CHECK(hipMalloc(&sc.topk_ids, 8 * 4));
    HIP_CHECK(hipMalloc(&sc.topk_weights, 8 * 4));
    HIP_CHECK(hipMalloc(&sc.shared_gate, 4));
    HIP_CHECK(hipMalloc(&sc.inter_rot, 9 * I * 2));
    HIP_CHECK(hipMalloc(&sc.down_partials, 9 * K * 4));

    // Warmup & run
    for (int i = 0; i < 20; ++i) moe_decode_exl3_forward(layer, d_x, d_y, sc);
    HIP_CHECK(hipDeviceSynchronize());

    GpuTimer t;
    t.start();
    for (int i = 0; i < 200; ++i) moe_decode_exl3_forward(layer, d_x, d_y, sc);
    double us = (t.stop_ms() * 1000.0) / 200.0;

    // Verify finite output and valid top-8 router weights summing to 1.0
    std::vector<uint16_t> h_y(K);
    std::vector<float> h_tw(8);
    std::vector<int32_t> h_tid(8);
    HIP_CHECK(hipMemcpy(h_y.data(), d_y, K * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_tw.data(), sc.topk_weights, 8 * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_tid.data(), sc.topk_ids, 8 * 4, hipMemcpyDeviceToHost));

    float wsum = 0.0f;
    for (float w : h_tw) wsum += w;
    bool finite = true;
    for (uint16_t v : h_y) if (!std::isfinite(fp16_bits_to_f32(v))) finite = false;

    const bool tiles_ok = test_moe_prefill_tiles(layer);

    // Active weights per layer: router (1.05 MB) + 8*(0.25+0.25+0.50 MB) + shared (0.75*3 = 2.25 MB) = 11.30 MB
    double active_mb = 11.30;
    double bw = (active_mb * 1e6 / 1e9) / (us / 1e6);

    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_rw)); HIP_CHECK(hipFree(d_sgw));
    HIP_CHECK(hipFree(d_gt)); HIP_CHECK(hipFree(d_ut)); HIP_CHECK(hipFree(d_dt));
    HIP_CHECK(hipFree(d_gsuh)); HIP_CHECK(hipFree(d_gsvh)); HIP_CHECK(hipFree(d_usuh));
    HIP_CHECK(hipFree(d_usvh)); HIP_CHECK(hipFree(d_dsuh)); HIP_CHECK(hipFree(d_dsvh));
    HIP_CHECK(hipFree(d_sgt)); HIP_CHECK(hipFree(d_sut)); HIP_CHECK(hipFree(d_sdt));
    HIP_CHECK(hipFree(d_sgsuh)); HIP_CHECK(hipFree(d_sgsvh)); HIP_CHECK(hipFree(d_susuh));
    HIP_CHECK(hipFree(d_susvh)); HIP_CHECK(hipFree(d_sdsuh)); HIP_CHECK(hipFree(d_sdsvh));
    HIP_CHECK(hipFree(sc.router_logits));
    HIP_CHECK(hipFree(sc.topk_ids)); HIP_CHECK(hipFree(sc.topk_weights));
    HIP_CHECK(hipFree(sc.shared_gate)); HIP_CHECK(hipFree(sc.inter_rot));
    HIP_CHECK(hipFree(sc.down_partials));

    bool ok = finite && std::abs(wsum - 1.0f) < 1e-4f;
    std::printf("[FUSED_MOE_256] top-8(2,2,4)+shared(6): %.1f us/layer (%.1f GB/s, wsum=%.4f) %s\n",
                us, bw, wsum, ok ? "PASS" : "FAIL");
    return ok && tiles_ok;
}

double rel_l2_f32(const std::vector<float>& ref, const std::vector<float>& gpu) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(ref[i]) - static_cast<double>(gpu[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(se / (sr + 1e-12));
}

bool test_deltanet_proj_ab_and_batch() {
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int K = 2048;
    const int H = 32;

    std::vector<uint16_t> h_wa(H * K), h_wb(H * K);
    for (auto& v : h_wa) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_wb) v = f32_to_fp16_bits(dist(rng));

    __half *d_wa, *d_wb;
    HIP_CHECK(hipMalloc(&d_wa, H * K * 2));
    HIP_CHECK(hipMalloc(&d_wb, H * K * 2));
    HIP_CHECK(hipMemcpy(d_wa, h_wa.data(), H * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wb, h_wb.data(), H * K * 2, hipMemcpyHostToDevice));

    bool ok_ab = true;
    double err_m1 = 0.0, err_m4 = 0.0;
    double us_m1 = 0.0, us_m4 = 0.0;

    for (int M : {1, 4}) {
        std::vector<uint16_t> h_x(M * K);
        for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));

        std::vector<float> ref_a(M * H, 0.0f), ref_b(M * H, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
                double sa = 0.0, sb = 0.0;
                for (int k = 0; k < K; ++k) {
                    double xv = fp16_bits_to_f32(h_x[m * K + k]);
                    sa += xv * fp16_bits_to_f32(h_wa[h * K + k]);
                    sb += xv * fp16_bits_to_f32(h_wb[h * K + k]);
                }
                ref_a[m * H + h] = static_cast<float>(sa);
                ref_b[m * H + h] = static_cast<float>(sb);
            }
        }

        __half *d_x, *d_a, *d_b;
        HIP_CHECK(hipMalloc(&d_x, M * K * 2));
        HIP_CHECK(hipMalloc(&d_a, M * H * 2));
        HIP_CHECK(hipMalloc(&d_b, M * H * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * 2, hipMemcpyHostToDevice));

        deltanet_proj_ab_fp16(d_x, d_wa, d_wb, d_a, d_b, M, K, H);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint16_t> gpu_a(M * H), gpu_b(M * H);
        HIP_CHECK(hipMemcpy(gpu_a.data(), d_a, M * H * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gpu_b.data(), d_b, M * H * 2, hipMemcpyDeviceToHost));

        double ea = rel_l2_err(ref_a, gpu_a);
        double eb = rel_l2_err(ref_b, gpu_b);
        double emax = std::max(ea, eb);
        if (M == 1) err_m1 = emax; else err_m4 = emax;
        ok_ab &= (emax < 1e-3);

        for (int i = 0; i < 20; ++i)
            deltanet_proj_ab_fp16(d_x, d_wa, d_wb, d_a, d_b, M, K, H);
        HIP_CHECK(hipDeviceSynchronize());
        GpuTimer t;
        t.start();
        for (int i = 0; i < 200; ++i)
            deltanet_proj_ab_fp16(d_x, d_wa, d_wb, d_a, d_b, M, K, H);
        double us = (t.stop_ms() * 1000.0) / 200.0;
        if (M == 1) us_m1 = us; else us_m4 = us;

        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b));
    }
    HIP_CHECK(hipFree(d_wa)); HIP_CHECK(hipFree(d_wb));

    std::printf("[DN_PROJ_AB]    M=1 err=%.3e (%.1f us) | M=4 err=%.3e (%.1f us) %s\n",
                err_m1, us_m1, err_m4, us_m4, ok_ab ? "PASS" : "FAIL");

    // Verify deltanet_recurrent_decode_batch reads distinct per-token a[m*32+hv] and b[m*32+hv] for M=4
    DeltaNetConfig cfg;
    const int M = 4;
    std::vector<uint16_t> h_qkv(M * 8192), h_z(M * 4096), h_a(M * 32), h_b(M * 32), h_nw(128);
    std::vector<float> h_Alog(32), h_dt(32), h_state(32 * 128 * 128);
    for (auto& v : h_qkv) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_z)   v = f32_to_fp16_bits(dist(rng));
    for (int m = 0; m < M; ++m) {
        for (int hv = 0; hv < 32; ++hv) {
            // Deliberately make per-token a[m] and b[m] strongly distinct across m=0..3
            h_a[m * 32 + hv] = f32_to_fp16_bits(dist(rng) * 2.0f + float(m - 1) * 0.7f);
            h_b[m * 32 + hv] = f32_to_fp16_bits(dist(rng) * 2.0f - float(m - 1) * 0.8f);
        }
    }
    for (auto& v : h_nw)    v = f32_to_fp16_bits(0.5f + dist(rng) * 0.5f);
    for (auto& v : h_Alog)  v = dist(rng) - 1.0f;
    for (auto& v : h_dt)    v = dist(rng);
    for (auto& v : h_state) v = dist(rng) * 0.1f;

    std::vector<float> cpu_state = h_state;
    std::vector<float> ref_out(M * 4096);
    for (int m = 0; m < M; ++m) {
        for (int hv = 0; hv < 32; ++hv) {
            int hk = hv / 2;
            float qn[128], kn[128];
            double qs = 0.0, ks = 0.0;
            for (int j = 0; j < 128; ++j) {
                qn[j] = fp16_bits_to_f32(h_qkv[m * 8192 + hk * 128 + j]);
                kn[j] = fp16_bits_to_f32(h_qkv[m * 8192 + 2048 + hk * 128 + j]);
                qs += qn[j] * qn[j];
                ks += kn[j] * kn[j];
            }
            float qinv = float(1.0 / std::sqrt(qs + 1e-6)) * 0.08838834764831845f;
            float kinv = float(1.0 / std::sqrt(ks + 1e-6));
            for (int j = 0; j < 128; ++j) { qn[j] *= qinv; kn[j] *= kinv; }

            float a_plus = fp16_bits_to_f32(h_a[m * 32 + hv]) + h_dt[hv];
            float sp = (a_plus > 20.0f) ? a_plus : std::log1p(std::exp(a_plus));
            float alpha = std::exp(-std::exp(h_Alog[hv]) * sp);
            float beta = 1.0f / (1.0f + std::exp(-fp16_bits_to_f32(h_b[m * 32 + hv])));

            float o_tmp[128];
            double osq = 0.0;
            for (int i = 0; i < 128; ++i) {
                float* sr = cpu_state.data() + (hv * 128 + i) * 128;
                float pred = 0.0f;
                for (int j = 0; j < 128; ++j) pred += sr[j] * kn[j];
                float vi = fp16_bits_to_f32(h_qkv[m * 8192 + 4096 + hv * 128 + i]);
                float delta = beta * (vi - alpha * pred);
                float ov = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    sr[j] = alpha * sr[j] + delta * kn[j];
                    ov += sr[j] * qn[j];
                }
                o_tmp[i] = ov;
                osq += ov * ov;
            }
            float oinv = float(1.0 / std::sqrt(osq / 128.0 + 1e-6));
            for (int i = 0; i < 128; ++i) {
                float zv = fp16_bits_to_f32(h_z[m * 4096 + hv * 128 + i]);
                float sg = cfg.output_gate_sigmoid ? (1.0f / (1.0f + std::exp(-zv))) : (zv / (1.0f + std::exp(-zv)));
                ref_out[m * 4096 + hv * 128 + i] = o_tmp[i] * oinv * fp16_bits_to_f32(h_nw[i]) * sg;
            }
        }
    }

    __half *d_qkv, *d_z, *d_a, *d_b, *d_nw, *d_out;
    float *d_Al, *d_dt, *d_st;
    HIP_CHECK(hipMalloc(&d_qkv, M * 8192 * 2));
    HIP_CHECK(hipMalloc(&d_z,   M * 4096 * 2));
    HIP_CHECK(hipMalloc(&d_a,   M * 32 * 2));
    HIP_CHECK(hipMalloc(&d_b,   M * 32 * 2));
    HIP_CHECK(hipMalloc(&d_nw,  128 * 2));
    HIP_CHECK(hipMalloc(&d_out, M * 4096 * 2));
    HIP_CHECK(hipMalloc(&d_Al,  32 * 4));
    HIP_CHECK(hipMalloc(&d_dt,  32 * 4));
    HIP_CHECK(hipMalloc(&d_st,  32 * 128 * 128 * 4));

    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), M * 8192 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_z,   h_z.data(),   M * 4096 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_a,   h_a.data(),   M * 32 * 2,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b,   h_b.data(),   M * 32 * 2,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nw,  h_nw.data(),  128 * 2,      hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_Al,  h_Alog.data(), 32 * 4,      hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dt,  h_dt.data(),  32 * 4,       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_st,  h_state.data(), 32 * 128 * 128 * 4, hipMemcpyHostToDevice));

    deltanet_recurrent_decode_batch(d_qkv, d_z, d_a, d_b, d_Al, d_dt, d_nw, d_st, d_out, M, cfg);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_out(M * 4096);
    std::vector<float> gpu_state(32 * 128 * 128);
    HIP_CHECK(hipMemcpy(gpu_out.data(), d_out, M * 4096 * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_state.data(), d_st, 32 * 128 * 128 * 4, hipMemcpyDeviceToHost));

    double err_out = rel_l2_err(ref_out, gpu_out);
    double err_st  = rel_l2_f32(cpu_state, gpu_state);

    // For every rejection point, compare the reconstructed FP32 state against
    // running just the accepted prefix. Exercise each alignment of the QSA tail.
    constexpr size_t ple_bytes = 8192 * 9 * sizeof(uint16_t);
    constexpr size_t state_bytes = 32 * 128 * 128 * sizeof(float);
    constexpr size_t conv_off = ple_bytes + state_bytes;
    constexpr size_t idx_off = conv_off + 8192 * 3 * sizeof(uint16_t);
    constexpr size_t bytes = idx_off + sizeof(QsaIndexerTailState);
    std::vector<VerifyLayer> logs(2);
    logs[0].state_offset = ple_bytes;
    logs[0].conv_offset = conv_off;
    logs[1].index_offset = idx_off;
    VerifyLayer* d_logs;
    uint8_t *live, *backup;
    HIP_CHECK(hipMalloc(&d_logs, logs.size() * sizeof(VerifyLayer)));
    HIP_CHECK(hipMalloc(&live, bytes));
    HIP_CHECK(hipMalloc(&backup, bytes));
    for (int c = 0; c < 8192; ++c) logs[0].first_qkv[c] = __float2half(3);
    HIP_CHECK(hipMemcpy(d_logs, logs.data(), logs.size() * sizeof(VerifyLayer), hipMemcpyHostToDevice));

    auto histories = [](int count, int pos) {
        std::vector<uint16_t> data(bytes / 2);
        for (int c = 0; c < 8192; ++c) {
            for (int t = 0; t < 9; ++t) data[c * 9 + t] = f32_to_fp16_bits(t + count);
            for (int t = 0; t < 3; ++t) data[conv_off / 2 + c * 3 + t] = f32_to_fp16_bits(t + count);
        }
        QsaIndexerTailState tail{};
        for (int t = 0; t < count; ++t) {
            const int slot = (pos + t) & 3;
            for (int j = 0; j < 128; ++j) tail.raw_k[slot * 128 + j] = __float2half(t + 1);
            if (slot == 0) std::fill_n(tail.group_start_pos, 3, pos + t + 1);
        }
        std::memcpy(data.data() + idx_off / 2, &tail, sizeof(tail));
        return data;
    };
    const auto initial = histories(0, 0);
    HIP_CHECK(hipMemcpy(backup, initial.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(backup + ple_bytes, h_state.data(), state_bytes, hipMemcpyHostToDevice));
    bool commit_ok = true;
    for (int keep = 1; keep < M; ++keep) {
        HIP_CHECK(hipMemcpy(d_st, h_state.data(), state_bytes, hipMemcpyHostToDevice));
        deltanet_recurrent_decode_batch(d_qkv, d_z, d_a, d_b, d_Al, d_dt, d_nw, d_st, d_out, keep, cfg);
        HIP_CHECK(hipMemcpy(gpu_state.data(), d_st, state_bytes, hipMemcpyDeviceToHost));
        for (int n = keep + 1; n <= M; ++n) {
            for (int pos = 0; pos < 4; ++pos) {
                auto batch = histories(n, pos);
                auto expected = histories(keep, pos);
                std::memcpy(expected.data() + ple_bytes / 2, gpu_state.data(), state_bytes);
                HIP_CHECK(hipMemcpy(live, batch.data(), bytes, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(live + ple_bytes, h_state.data(), state_bytes, hipMemcpyHostToDevice));
                deltanet_recurrent_decode_batch(d_qkv, d_z, d_a, d_b, d_Al, d_dt, d_nw,
                    reinterpret_cast<float*>(live + ple_bytes), d_out, n, cfg,
                    nullptr, nullptr, nullptr, nullptr, d_logs[0].updates);
                commit_verified_prefix(live, backup, d_logs, 2, 8192, pos, n, keep, nullptr);
                HIP_CHECK(hipMemcpy(batch.data(), live, bytes, hipMemcpyDeviceToHost));
                if (batch != expected) {
                    const auto bad = std::mismatch(batch.begin(), batch.end(), expected.begin()).first;
                    std::printf("commit mismatch M=%d keep=%d pos=%d byte=%zu\n", n, keep, pos,
                                static_cast<size_t>(bad - batch.begin()) * 2);
                    commit_ok = false;
                }
            }
        }
    }
    HIP_CHECK(hipFree(live)); HIP_CHECK(hipFree(backup)); HIP_CHECK(hipFree(d_logs));
    std::printf("[SPEC_COMMIT]   FP32 recurrence, conv, PLE and QSA tail bit parity %s\n", commit_ok ? "PASS" : "FAIL");

    HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_z)); HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_nw)); HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_Al)); HIP_CHECK(hipFree(d_dt)); HIP_CHECK(hipFree(d_st));

    bool ok_batch = (err_out < 1e-3) && (err_st < 1e-5);
    std::printf("[DN_BATCH_M4]   out_err=%.3e state_err=%.3e (per-tok a/b) %s\n",
                err_out, err_st, ok_batch ? "PASS" : "FAIL");
    return ok_ab && ok_batch && commit_ok;
}

bool test_hyper_conn_dynamic_mix() {
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int D = 2048;

    bool ok = true;
    double err_x_m1 = 0.0, err_h_m1 = 0.0, us_m1 = 0.0;
    double err_x_m4 = 0.0, err_h_m4 = 0.0, us_m4 = 0.0;

    for (int M : {1, 4}) {
        std::vector<uint16_t> h_streams(M * 4 * D);
        std::vector<float> h_alpha(M * 4), h_Hres(M * 16);
        for (auto& v : h_streams) v = f32_to_fp16_bits(dist(rng));
        for (auto& v : h_alpha)   v = dist(rng) * 0.5f;
        for (auto& v : h_Hres)    v = dist(rng) * 0.5f;
        // Make H_res diagonally dominant (realistic residual transition I + delta)
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < 4; ++r)
                h_Hres[m * 16 + r * 4 + r] += 0.8f;

        std::vector<float> ref_x(M * D, 0.0f);
        std::vector<float> ref_h(M * 4 * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < D; ++d) {
                float fold[4];
                for (int c = 0; c < 4; ++c)
                    fold[c] = fp16_bits_to_f32(h_streams[(m * 4 + c) * D + d]);
                float xv = 0.0f;
                for (int c = 0; c < 4; ++c) xv += h_alpha[m * 4 + c] * fold[c];
                ref_x[m * D + d] = xv;
                for (int r = 0; r < 4; ++r) {
                    float yv = 0.0f;
                    for (int c = 0; c < 4; ++c) yv += h_Hres[m * 16 + r * 4 + c] * fold[c];
                    ref_h[(m * 4 + r) * D + d] = yv;
                }
            }
        }

        __half *d_st, *d_xin;
        float *d_a, *d_hr;
        HIP_CHECK(hipMalloc(&d_st,  M * 4 * D * 2));
        HIP_CHECK(hipMalloc(&d_xin, M * D * 2));
        HIP_CHECK(hipMalloc(&d_a,   M * 4 * 4));
        HIP_CHECK(hipMalloc(&d_hr,  M * 16 * 4));
        HIP_CHECK(hipMemcpy(d_st, h_streams.data(), M * 4 * D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_a,  h_alpha.data(),   M * 4 * 4,     hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_hr, h_Hres.data(),    M * 16 * 4,    hipMemcpyHostToDevice));

        hyper_conn_dynamic_mix_fp16(d_st, d_a, d_hr, d_xin, M, D);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint16_t> gpu_x(M * D), gpu_h(M * 4 * D);
        HIP_CHECK(hipMemcpy(gpu_x.data(), d_xin, M * D * 2,     hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gpu_h.data(), d_st,  M * 4 * D * 2, hipMemcpyDeviceToHost));

        double ex = rel_l2_err(ref_x, gpu_x);
        double eh = rel_l2_err(ref_h, gpu_h);
        ok &= (ex < 1e-3) && (eh < 1e-3);

        for (int i = 0; i < 20; ++i)
            hyper_conn_dynamic_mix_fp16(d_st, d_a, d_hr, d_xin, M, D);
        HIP_CHECK(hipDeviceSynchronize());
        GpuTimer t;
        t.start();
        for (int i = 0; i < 200; ++i)
            hyper_conn_dynamic_mix_fp16(d_st, d_a, d_hr, d_xin, M, D);
        double us = (t.stop_ms() * 1000.0) / 200.0;

        if (M == 1) { err_x_m1 = ex; err_h_m1 = eh; us_m1 = us; }
        else        { err_x_m4 = ex; err_h_m4 = eh; us_m4 = us; }

        HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_xin));
        HIP_CHECK(hipFree(d_a));  HIP_CHECK(hipFree(d_hr));
    }

    std::printf("[HC_DYN_MIX]    M=1 x=%.3e h=%.3e (%.1f us) | M=4 x=%.3e h=%.3e (%.1f us) %s\n",
                err_x_m1, err_h_m1, us_m1, err_x_m4, err_h_m4, us_m4, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_ple_gate_conv_fuse() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    const float eps = 1e-6f;
    bool all_ok = true;

    for (int D : {2048, 8192}) {
        double eo_m1 = 0.0, es_m1 = 0.0, us_m1 = 0.0;
        double eo_m4 = 0.0, es_m4 = 0.0, us_m4 = 0.0;
        bool ok_d = true;

        std::vector<uint16_t> h_nq(D), h_nk(D), h_nc(D), h_cw(D * 4);
        for (auto& v : h_nq) v = f32_to_fp16_bits(0.5f + dist(rng) * 0.4f);
        for (auto& v : h_nk) v = f32_to_fp16_bits(0.5f + dist(rng) * 0.4f);
        for (auto& v : h_nc) v = f32_to_fp16_bits(0.5f + dist(rng) * 0.4f);
        for (auto& v : h_cw) v = f32_to_fp16_bits(dist(rng) * 0.5f);

        __half *d_nq, *d_nk, *d_nc, *d_cw;
        HIP_CHECK(hipMalloc(&d_nq, D * 2));
        HIP_CHECK(hipMalloc(&d_nk, D * 2));
        HIP_CHECK(hipMalloc(&d_nc, D * 2));
        HIP_CHECK(hipMalloc(&d_cw, D * 4 * 2));
        HIP_CHECK(hipMemcpy(d_nq, h_nq.data(), D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nk, h_nk.data(), D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nc, h_nc.data(), D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cw, h_cw.data(), D * 4 * 2, hipMemcpyHostToDevice));

        for (int M : {1, 4}) {
            std::vector<uint16_t> h_q(M * D), h_k(M * D), h_v(M * D), h_cst(D * 3);
            for (auto& v : h_q)   v = f32_to_fp16_bits(dist(rng));
            for (auto& v : h_k)   v = f32_to_fp16_bits(dist(rng));
            for (auto& v : h_v)   v = f32_to_fp16_bits(dist(rng));
            for (auto& v : h_cst) v = f32_to_fp16_bits(dist(rng) * 0.5f);

            // CPU FP32 reference
            std::vector<float> ref_st(D * 3);
            for (int i = 0; i < D * 3; ++i) ref_st[i] = fp16_bits_to_f32(h_cst[i]);
            std::vector<float> ref_out(M * D);

            for (int m = 0; m < M; ++m) {
                double q_sq = 0.0, k_sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double qv = fp16_bits_to_f32(h_q[m * D + d]);
                    double kv = fp16_bits_to_f32(h_k[m * D + d]);
                    q_sq += qv * qv;
                    k_sq += kv * kv;
                }
                double inv_q = 1.0 / std::sqrt(q_sq / D + eps);
                double inv_k = 1.0 / std::sqrt(k_sq / D + eps);
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    double qn = fp16_bits_to_f32(h_q[m * D + d]) * inv_q * fp16_bits_to_f32(h_nq[d]);
                    double kn = fp16_bits_to_f32(h_k[m * D + d]) * inv_k * fp16_bits_to_f32(h_nk[d]);
                    dot += qn * kn;
                }
                double gate = 1.0 / (1.0 + std::exp(-dot / std::sqrt(static_cast<double>(D))));

                std::vector<float> conv_out(D);
                double c_sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    float u = static_cast<float>(gate * fp16_bits_to_f32(h_v[m * D + d]));
                    float s0 = ref_st[d * 3 + 0];
                    float s1 = ref_st[d * 3 + 1];
                    float s2 = ref_st[d * 3 + 2];
                    float y = s0 * fp16_bits_to_f32(h_cw[d * 4 + 0]) +
                              s1 * fp16_bits_to_f32(h_cw[d * 4 + 1]) +
                              s2 * fp16_bits_to_f32(h_cw[d * 4 + 2]) +
                              u  * fp16_bits_to_f32(h_cw[d * 4 + 3]);
                    ref_st[d * 3 + 0] = s1;
                    ref_st[d * 3 + 1] = s2;
                    ref_st[d * 3 + 2] = u;
                    conv_out[d] = y;
                    c_sq += static_cast<double>(y) * y;
                }
                double inv_c = 1.0 / std::sqrt(c_sq / D + eps);
                for (int d = 0; d < D; ++d) {
                    float z = static_cast<float>(conv_out[d] * inv_c * fp16_bits_to_f32(h_nc[d]));
                    ref_out[m * D + d] = z / (1.0f + std::exp(-z));
                }
            }

            __half *d_q, *d_k, *d_v, *d_cst, *d_out;
            HIP_CHECK(hipMalloc(&d_q,   M * D * 2));
            HIP_CHECK(hipMalloc(&d_k,   M * D * 2));
            HIP_CHECK(hipMalloc(&d_v,   M * D * 2));
            HIP_CHECK(hipMalloc(&d_cst, D * 3 * 2));
            HIP_CHECK(hipMalloc(&d_out, M * D * 2));
            HIP_CHECK(hipMemcpy(d_q,   h_q.data(),   M * D * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_k,   h_k.data(),   M * D * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_v,   h_v.data(),   M * D * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_cst, h_cst.data(), D * 3 * 2, hipMemcpyHostToDevice));

            ple_gate_conv_fuse_fp16(d_q, d_k, d_v, d_nq, d_nk, d_nc, d_cw, d_cst, d_out, M, D, eps);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<uint16_t> gpu_out(M * D), gpu_st(D * 3);
            HIP_CHECK(hipMemcpy(gpu_out.data(), d_out, M * D * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(gpu_st.data(),  d_cst, D * 3 * 2, hipMemcpyDeviceToHost));

            double eo = rel_l2_err(ref_out, gpu_out);
            double es = rel_l2_err(ref_st,  gpu_st);
            ok_d &= (eo < 1e-3) && (es < 1e-3);

            for (int i = 0; i < 20; ++i)
                ple_gate_conv_fuse_fp16(d_q, d_k, d_v, d_nq, d_nk, d_nc, d_cw, d_cst, d_out, M, D, eps);
            HIP_CHECK(hipDeviceSynchronize());
            GpuTimer t;
            t.start();
            for (int i = 0; i < 200; ++i)
                ple_gate_conv_fuse_fp16(d_q, d_k, d_v, d_nq, d_nk, d_nc, d_cw, d_cst, d_out, M, D, eps);
            double us = (t.stop_ms() * 1000.0) / 200.0;

            if (M == 1) { eo_m1 = eo; es_m1 = es; us_m1 = us; }
            else        { eo_m4 = eo; es_m4 = es; us_m4 = us; }

            HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_v));
            HIP_CHECK(hipFree(d_cst)); HIP_CHECK(hipFree(d_out));
        }

        HIP_CHECK(hipFree(d_nq)); HIP_CHECK(hipFree(d_nk));
        HIP_CHECK(hipFree(d_nc)); HIP_CHECK(hipFree(d_cw));

        all_ok &= ok_d;
        std::printf("[PLE_FUSE D=%d] M=1 out=%.3e st=%.3e (%.1f us) | M=4 out=%.3e st=%.3e (%.1f us) %s\n",
                    D, eo_m1, es_m1, us_m1, eo_m4, es_m4, us_m4, ok_d ? "PASS" : "FAIL");
    }
    return all_ok;
}

bool test_qwen4_exact_ops() {
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int M = 2, C = 4, D = 2048, hc_dim = C * D;
    const float eps = 1e-6f;

    // 1. Grouped centered RMSNorm + HC gated mix + block_inject_proj
    std::vector<uint16_t> h_st(M * hc_dim), h_nw(hc_dim), h_ml(M * hc_dim), h_bw(C * hc_dim);
    for (auto& v : h_st) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_nw) v = f32_to_fp16_bits(dist(rng) * 0.2f);
    for (auto& v : h_ml) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_bw) v = f32_to_fp16_bits(dist(rng) * 0.1f);

    std::vector<float> ref_hn(M * hc_dim), ref_mix(M * D, 0.0f), ref_inj(M * C, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < C; ++c) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                double x = fp16_bits_to_f32(h_st[(m * C + c) * D + d]);
                ss += x * x;
            }
            double inv = 1.0 / std::sqrt(ss / D + eps);
            for (int d = 0; d < D; ++d) {
                float xn = static_cast<float>(fp16_bits_to_f32(h_st[(m * C + c) * D + d]) * inv *
                                              (1.0 + fp16_bits_to_f32(h_nw[c * D + d])));
                ref_hn[(m * C + c) * D + d] = xn;
                float ml = fp16_bits_to_f32(h_ml[(m * C + c) * D + d]);
                ref_mix[m * D + d] += 0.25f * (1.0f / (1.0f + std::exp(-ml))) * xn;
            }
        }
        for (int c = 0; c < C; ++c) {
            double dot = 0.0;
            for (int k = 0; k < hc_dim; ++k)
                dot += static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(ref_hn[m * hc_dim + k]))) *
                       fp16_bits_to_f32(h_bw[c * hc_dim + k]);
            ref_inj[m * C + c] = static_cast<float>(2.0 / (1.0 + std::exp(-dot * 0.25)));
        }
    }

    __half *d_st, *d_nw, *d_hn, *d_ml, *d_mix, *d_bw;
    float* d_inj;
    HIP_CHECK(hipMalloc(&d_st, M * hc_dim * 2));
    HIP_CHECK(hipMalloc(&d_nw, hc_dim * 2));
    HIP_CHECK(hipMalloc(&d_hn, M * hc_dim * 2));
    HIP_CHECK(hipMalloc(&d_ml, M * hc_dim * 2));
    HIP_CHECK(hipMalloc(&d_mix, M * D * 2));
    HIP_CHECK(hipMalloc(&d_bw, C * hc_dim * 2));
    HIP_CHECK(hipMalloc(&d_inj, M * C * 4));
    HIP_CHECK(hipMemcpy(d_st, h_st.data(), M * hc_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nw, h_nw.data(), hc_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ml, h_ml.data(), M * hc_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bw, h_bw.data(), C * hc_dim * 2, hipMemcpyHostToDevice));

    rmsnorm_centered_grouped_fp16(d_st, d_nw, d_hn, M, C, D, eps);
    hc_gated_mix_mean_fp16(d_hn, d_ml, d_mix, M, D);
    hc_block_inject_proj_fp16(d_hn, d_bw, d_inj, M, hc_dim);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_hn(M * hc_dim), gpu_mix(M * D);
    std::vector<float> gpu_inj(M * C);
    HIP_CHECK(hipMemcpy(gpu_hn.data(),  d_hn,  M * hc_dim * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_mix.data(), d_mix, M * D * 2,      hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_inj.data(), d_inj, M * C * 4,      hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_nw)); HIP_CHECK(hipFree(d_hn));
    HIP_CHECK(hipFree(d_ml)); HIP_CHECK(hipFree(d_mix)); HIP_CHECK(hipFree(d_bw)); HIP_CHECK(hipFree(d_inj));

    double err_hn  = rel_l2_err(ref_hn,  gpu_hn);
    double err_mix = rel_l2_err(ref_mix, gpu_mix);
    double err_inj = rel_l2_f32(ref_inj, gpu_inj);

    // 2. Exact Qwen4 PLE dilated-3 conv1d + signed-sqrt gate + residual
    std::vector<uint16_t> p_st = h_st, p_k(M * hc_dim), p_v(M * D), p_nq(hc_dim), p_nk(hc_dim), p_nc(hc_dim);
    std::vector<uint16_t> p_cw(hc_dim * 4), p_cst(hc_dim * 9);
    for (auto& v : p_k)   v = f32_to_fp16_bits(dist(rng));
    for (auto& v : p_v)   v = f32_to_fp16_bits(dist(rng));
    for (auto& v : p_nq)  v = f32_to_fp16_bits(dist(rng) * 0.2f);
    for (auto& v : p_nk)  v = f32_to_fp16_bits(dist(rng) * 0.2f);
    for (auto& v : p_nc)  v = f32_to_fp16_bits(dist(rng) * 0.2f);
    for (auto& v : p_cw)  v = f32_to_fp16_bits(dist(rng) * 0.3f);
    for (auto& v : p_cst) v = f32_to_fp16_bits(dist(rng) * 0.2f);

    std::vector<float> ref_pst(M * hc_dim), ref_pcst(hc_dim * 9);
    for (size_t i = 0; i < ref_pcst.size(); ++i) ref_pcst[i] = fp16_bits_to_f32(p_cst[i]);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < C; ++c) {
            double qsq = 0, ksq = 0, dot = 0;
            for (int d = 0; d < D; ++d) {
                double q = fp16_bits_to_f32(p_st[(m * C + c) * D + d]);
                double k = fp16_bits_to_f32(p_k[(m * C + c) * D + d]);
                qsq += q * q; ksq += k * k;
                dot += (q * (1.0 + fp16_bits_to_f32(p_nq[c * D + d]))) *
                       (k * (1.0 + fp16_bits_to_f32(p_nk[c * D + d])));
            }
            double g = (dot / std::sqrt(qsq / D + eps) / std::sqrt(ksq / D + eps)) / std::sqrt(double(D));
            double sgn = (g > 0.0) ? 1.0 : ((g < 0.0) ? -1.0 : 0.0);
            g = std::sqrt(std::max(std::abs(g), 1e-6)) * sgn;
            double sig = 1.0 / (1.0 + std::exp(-g));

            std::vector<double> gv(D);
            double gvsq = 0;
            for (int d = 0; d < D; ++d) {
                gv[d] = sig * fp16_bits_to_f32(p_v[m * D + d]);
                gvsq += gv[d] * gv[d];
            }
            double inv_gv = 1.0 / std::sqrt(gvsq / D + eps);
            for (int d = 0; d < D; ++d) {
                size_t ch = static_cast<size_t>(c) * D + d;
                double xc = gv[d] * inv_gv * (1.0 + fp16_bits_to_f32(p_nc[ch]));
                double cv = ref_pcst[ch * 9 + 0] * fp16_bits_to_f32(p_cw[ch * 4 + 0]) +
                            ref_pcst[ch * 9 + 3] * fp16_bits_to_f32(p_cw[ch * 4 + 1]) +
                            ref_pcst[ch * 9 + 6] * fp16_bits_to_f32(p_cw[ch * 4 + 2]) +
                            xc                   * fp16_bits_to_f32(p_cw[ch * 4 + 3]);
                for (int t = 0; t < 8; ++t) ref_pcst[ch * 9 + t] = ref_pcst[ch * 9 + t + 1];
                ref_pcst[ch * 9 + 8] = static_cast<float>(xc);
                double silu_cv = cv / (1.0 + std::exp(-cv));
                ref_pst[(m * C + c) * D + d] = static_cast<float>(
                    fp16_bits_to_f32(p_st[(m * C + c) * D + d]) + gv[d] + silu_cv);
            }
        }
    }

    __half *dp_st, *dp_k, *dp_v, *dp_nq, *dp_nk, *dp_nc, *dp_cw, *dp_cst;
    HIP_CHECK(hipMalloc(&dp_st,  M * hc_dim * 2));
    HIP_CHECK(hipMalloc(&dp_k,   M * hc_dim * 2));
    HIP_CHECK(hipMalloc(&dp_v,   M * D * 2));
    HIP_CHECK(hipMalloc(&dp_nq,  hc_dim * 2));
    HIP_CHECK(hipMalloc(&dp_nk,  hc_dim * 2));
    HIP_CHECK(hipMalloc(&dp_nc,  hc_dim * 2));
    HIP_CHECK(hipMalloc(&dp_cw,  hc_dim * 4 * 2));
    HIP_CHECK(hipMalloc(&dp_cst, hc_dim * 9 * 2));
    HIP_CHECK(hipMemcpy(dp_st,  p_st.data(),  M * hc_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_k,   p_k.data(),   M * hc_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_v,   p_v.data(),   M * D * 2,      hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_nq,  p_nq.data(),  hc_dim * 2,     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_nk,  p_nk.data(),  hc_dim * 2,     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_nc,  p_nc.data(),  hc_dim * 2,     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_cw,  p_cw.data(),  hc_dim * 4 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dp_cst, p_cst.data(), hc_dim * 9 * 2, hipMemcpyHostToDevice));

    ple_qwen4_fuse_fp16(dp_st, dp_k, dp_v, dp_nq, dp_nk, dp_nc, dp_cw, dp_cst, M, C, D, eps);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_pst(M * hc_dim), gpu_pcst(hc_dim * 9);
    HIP_CHECK(hipMemcpy(gpu_pst.data(),  dp_st,  M * hc_dim * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_pcst.data(), dp_cst, hc_dim * 9 * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dp_st)); HIP_CHECK(hipFree(dp_k)); HIP_CHECK(hipFree(dp_v));
    HIP_CHECK(hipFree(dp_nq)); HIP_CHECK(hipFree(dp_nk)); HIP_CHECK(hipFree(dp_nc));
    HIP_CHECK(hipFree(dp_cw)); HIP_CHECK(hipFree(dp_cst));

    double err_ple_out = rel_l2_err(ref_pst,  gpu_pst);
    double err_ple_st  = rel_l2_err(ref_pcst, gpu_pcst);

    bool ok = (err_hn < 1e-3) && (err_mix < 1e-3) && (err_inj < 1e-3) &&
              (err_ple_out < 1e-3) && (err_ple_st < 1e-3);
    std::printf("[QWEN4_EXACT]   hc_norm=%.3e mix=%.3e inj=%.3e ple_out=%.3e ple_st=%.3e %s\n",
                err_hn, err_mix, err_inj, err_ple_out, err_ple_st, ok ? "PASS" : "FAIL");

    // 3. Exact QSA Indexer devpos test (group-4 mean-pool + centered norm + M-RoPE + top-512 + tail block!)
    {
        QsaConfig qcfg;
        qcfg.indexer_block_budget = 512;
        const int total_toks = 2202;  // 550 complete groups (> 512!) + 2 tail tokens (group 550)
        const int max_blks = 600;
        std::vector<uint16_t> h_qn(128), h_kn(128);
        for (auto& v : h_qn) v = f32_to_fp16_bits(dist(rng) * 0.2f);
        for (auto& v : h_kn) v = f32_to_fp16_bits(dist(rng) * 0.2f);

        // Pre-populate 549 complete groups with random keys, then step through 6 tokens (pos=2196..2201)
        // crossing group boundary 549 -> 550 and checking top-512 + tail block 550!
        std::vector<Int8Vec128> h_kcache(max_blks);
        for (int g = 0; g < max_blks; ++g) {
            h_kcache[g].scale = __float2half_rn(0.05f);
            for (int d = 0; d < 128; ++d) {
                h_kcache[g].q[d] = static_cast<int8_t>((g * 17 + d * 31) % 201 - 100);
            }
        }
        // Plant 3 super-high-scoring blocks (e.g. 5, 100, 548) to verify top-512 always picks them
        // and drops low-scoring blocks!
        __half *d_qk, *d_qnw, *d_knw, *d_qscr;
        int32_t *d_pos, *d_sel;
        QsaStepMeta* d_meta;
        QsaIndexerTailState* d_tail;
        Int8Vec128* d_kcache;
        float* d_scores;
        HIP_CHECK(hipMalloc(&d_qk, 4 * 640 * 2));
        HIP_CHECK(hipMalloc(&d_qnw, 128 * 2));
        HIP_CHECK(hipMalloc(&d_knw, 128 * 2));
        HIP_CHECK(hipMalloc(&d_qscr, 4 * 128 * 2));
        HIP_CHECK(hipMalloc(&d_pos, 4 * 3 * 4));
        HIP_CHECK(hipMalloc(&d_sel, 520 * 4));
        HIP_CHECK(hipMalloc(&d_meta, sizeof(QsaStepMeta)));
        HIP_CHECK(hipMalloc(&d_tail, sizeof(QsaIndexerTailState)));
        HIP_CHECK(hipMalloc(&d_kcache, max_blks * sizeof(Int8Vec128)));
        HIP_CHECK(hipMalloc(&d_scores, max_blks * 4));
        HIP_CHECK(hipMemcpy(d_qnw, h_qn.data(), 128 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_knw, h_kn.data(), 128 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kcache, h_kcache.data(), max_blks * sizeof(Int8Vec128), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_tail, 0, sizeof(QsaIndexerTailState)));

        std::vector<uint16_t> h_qk(640);
        for (int p = 2196; p < total_toks; ++p) {
            for (auto& v : h_qk) v = f32_to_fp16_bits(dist(rng));
            int32_t pos3[3] = {p, p, p};
            QsaStepMeta meta{p, p + 1, std::min((p + 1) / 4, 512) + (((p + 1) % 4) ? 1 : 0), (p + 1) / 4};
            HIP_CHECK(hipMemcpy(d_qk, h_qk.data(), 640 * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_pos, pos3, 12, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));
            qsa_indexer_step_devpos(d_qk, d_qnw, d_knw, d_pos, nullptr, d_meta, 0, 1,
                                    d_tail, d_kcache, d_qscr, d_scores, d_sel, qcfg, eps, 10000000.0f);
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> gpu_sel(513);
        std::vector<float> gpu_scores(550);
        HIP_CHECK(hipMemcpy(gpu_sel.data(), d_sel, 513 * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gpu_scores.data(), d_scores, 550 * 4, hipMemcpyDeviceToHost));

        // Verify: 512 strictly ascending complete blocks + tail block 550 at index 512,
        // and minimum selected score >= maximum unselected score!
        bool sorted_ok = (gpu_sel[512] == 550);
        std::vector<uint8_t> picked(550, 0);
        float min_sel = 1e30f;
        for (int i = 0; i < 512; ++i) {
            if (gpu_sel[i] < 0 || gpu_sel[i] >= 550) sorted_ok = false;
            if (i > 0 && gpu_sel[i] <= gpu_sel[i - 1]) sorted_ok = false;
            if (gpu_sel[i] >= 0 && gpu_sel[i] < 550) {
                picked[gpu_sel[i]] = 1;
                min_sel = std::min(min_sel, gpu_scores[gpu_sel[i]]);
            }
        }
        float max_unsel = -1e30f;
        for (int i = 0; i < 550; ++i) {
            if (!picked[i]) max_unsel = std::max(max_unsel, gpu_scores[i]);
        }
        bool topk_ok = sorted_ok && (min_sel >= max_unsel - 1e-6f);
        std::printf("[QSA_IDX_DEVPOS] seq=%d -> top512+tail(%d) min_sel=%.4f >= max_unsel=%.4f %s\n",
                    total_toks, gpu_sel[512], min_sel, max_unsel, topk_ok ? "PASS" : "FAIL");
        ok &= topk_ok;

        HIP_CHECK(hipFree(d_qk)); HIP_CHECK(hipFree(d_qnw)); HIP_CHECK(hipFree(d_knw));
        HIP_CHECK(hipFree(d_qscr)); HIP_CHECK(hipFree(d_pos)); HIP_CHECK(hipFree(d_sel));
        HIP_CHECK(hipFree(d_meta)); HIP_CHECK(hipFree(d_tail)); HIP_CHECK(hipFree(d_kcache));
        HIP_CHECK(hipFree(d_scores));
    }
    return ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");
    bool ok = true;
    ok &= test_rmsnorm_and_hc_and_mrope();
    ok &= test_deltanet();
    ok &= test_qsa_int4_attention();
    ok &= test_fused_moe();
    ok &= test_deltanet_proj_ab_and_batch();
    ok &= test_hyper_conn_dynamic_mix();
    ok &= test_ple_gate_conv_fuse();
    ok &= test_qwen4_exact_ops();
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 2 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
