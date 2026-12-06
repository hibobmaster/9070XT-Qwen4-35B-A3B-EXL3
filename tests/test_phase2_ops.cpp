#include "core/hip_utils.hpp"
#include "kernels/deltanet.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/hyper_conn.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/qsa_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
            float sg = zv / (1.0f + std::exp(-zv));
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
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 2 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
