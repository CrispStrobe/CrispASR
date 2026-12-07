#pragma once

// crispasr-diff arm for Cohere Transcribe 2 / Nano (`cohere_v2`).
// Reference: tools/reference_backends/cohere_v2.py (independent fp32 torch
// reference, dither off). Each stage runs on the REFERENCE input of that stage,
// so a failure localises to the stage itself rather than drift from upstream:
//
//   mel_spectrogram   ours from the raw audio
//   encoder           on the reference mel: pre-encode, layer-0 sub-stages,
//                     every layer, encoder_output
//   enc_bridge_output on the reference encoder_output
//   ctc_logits        on the reference encoder_output
//   llm_logits        greedy decode on the reference encoder_output with the
//                     reference prompt; every step's logits + the token ids
//   text              end to end from the audio (language / mode from
//                     CRISPASR_COHERE_V2_REF_LANG / _MODE, as for the dumper)

#include "cohere_v2.h"
#include "crispasr_diff.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace cohere_v2_diff {

using Ref = crispasr_diff::Ref;
using Report = crispasr_diff::Report;

struct Tally {
    int pass = 0, fail = 0, skip = 0;
};

inline void row(Tally& t, const char* name, const Report& r, float thr) {
    if (!r.found) {
        printf("[SKIP] %-24s (reference not in archive)\n", name);
        t.skip++;
        return;
    }
    const bool ok = r.is_pass(thr);
    printf("%s %-24s cos_min=%.6f  cos_mean=%.6f  max_abs=%.2e  norm_ratio=%.4f", ok ? "[PASS]" : "[FAIL]", name,
           r.cos_min, r.cos_mean, r.max_abs, r.norm_ratio);
    if (r.top1_total > 0)
        printf("  top1=%d/%d", r.top1_match, r.top1_total);
    if (r.n_nonfinite)
        printf("  non_finite=%zu", r.n_nonfinite);
    printf("\n");
    if (!ok && r.cos_min_row >= 0)
        printf("       worst row %lld of %lld: |cpp|=%.4g |ref|=%.4g\n", (long long)r.cos_min_row, (long long)r.n_rows,
               r.cos_min_norm_cpp, r.cos_min_norm_ref);
    ok ? t.pass++ : t.fail++;
}

// Returns the number of failed stages (0 = all pass); -1 if the model fails to load.
inline int run(const Ref& ref, const std::string& model_path, const std::vector<float>& samples, float thr) {
    const auto M = Ref::COS_FIRST_DIM; // dumps are row-major (frames, features)
    auto cp = cohere_v2_context_default_params();
    cp.n_threads = 4;
    cp.verbosity = 0;
    cp.use_gpu = std::getenv("CRISPASR_DIFF_USE_GPU") != nullptr;
    cohere_v2_context* ctx = cohere_v2_init_from_file(model_path.c_str(), cp);
    if (!ctx) {
        fprintf(stderr, "failed to load cohere_v2 model\n");
        return -1;
    }
    Tally t;
    const int n_mels = cohere_v2_n_mels(ctx);

    // ---- mel (ours) ----
    {
        int T = 0;
        float* mel = cohere_v2_compute_mel(ctx, samples.data(), (int)samples.size(), &T);
        row(t, "mel_spectrogram", ref.compare("mel_spectrogram", mel, (size_t)T * n_mels, M), thr);
        free(mel);
    }

    // ---- encoder on the reference mel ----
    {
        auto mel = ref.get_f32("mel_spectrogram");
        if (mel.first) {
            const int T_mel = (int)(mel.second / n_mels);
            const int L = cohere_v2_n_enc_layers(ctx), d = cohere_v2_d_enc(ctx);
            const size_t cap = (size_t)d * (T_mel / 8 + 8);
            std::vector<std::vector<float>> bufs((size_t)L + 5, std::vector<float>(cap));
            std::vector<float*> ptrs;
            for (auto& b : bufs)
                ptrs.push_back(b.data());
            int T_enc = 0, dd = 0;
            float* enc = cohere_v2_run_encoder(ctx, mel.first, T_mel, &T_enc, &dd, ptrs.data(), (int)ptrs.size());
            if (enc) {
                const size_t n = (size_t)T_enc * d;
                const char* fixed[5] = {"enc_pre_subsample_out", "L0_ff1", "L0_attn", "L0_conv", "L0_ff2"};
                for (int i = 0; i < 5; i++)
                    row(t, fixed[i], ref.compare(fixed[i], ptrs[i], n, M), thr);
                for (int il = 0; il < L; il++) {
                    const std::string nm = "encoder_layer_" + std::to_string(il);
                    row(t, nm.c_str(), ref.compare(nm, ptrs[(size_t)il + 5], n, M), thr);
                }
                row(t, "encoder_output", ref.compare("encoder_output", enc, n, M), thr);
                free(enc);
            }
        }
    }

    // ---- bridge / CTC / greedy decode on the reference encoder output ----
    auto e = ref.get_f32("encoder_output");
    if (e.first) {
        const int T_enc = (int)(e.second / cohere_v2_d_enc(ctx));
        if (float* br = cohere_v2_bridge(ctx, e.first, T_enc)) {
            row(t, "enc_bridge_output", ref.compare("enc_bridge_output", br, (size_t)T_enc * cohere_v2_d_dec(ctx), M),
                thr);
            free(br);
        }
        int V_ctc = 0;
        if (float* ctc = cohere_v2_ctc_logits(ctx, e.first, T_enc, &V_ctc)) {
            row(t, "ctc_logits", ref.compare("ctc_logits", ctc, (size_t)T_enc * V_ctc, M), thr);
            free(ctc);
        }

        auto pr = ref.get_f32("decoder_prompt_ids");
        auto am = ref.get_f32("llm_argmax");
        if (pr.first && am.first) {
            std::vector<int32_t> prompt(pr.second);
            for (size_t i = 0; i < pr.second; i++)
                prompt[i] = (int32_t)pr.first[i];
            int n_out = 0, n_steps = 0;
            float* logits = nullptr;
            const int max_new = (int)(am.second - pr.second) + 1; // allow the EOS step
            int32_t* ids = cohere_v2_decode_greedy(ctx, e.first, T_enc, prompt.data(), (int)prompt.size(), max_new,
                                                   &n_out, &logits, &n_steps);
            if (ids) {
                const int V = cohere_v2_vocab_size(ctx);
                const auto ref_logits = ref.get_f32("llm_logits");
                const int ref_steps = ref_logits.first ? (int)(ref_logits.second / V) : 0;
                const int steps = std::min(n_steps, ref_steps);
                if (steps > 0) {
                    row(t, "llm_logits", ref.compare("llm_logits", logits, (size_t)steps * V, M), thr);
                    Report a = ref.compare_argmax("llm_logits", logits, (size_t)steps * V);
                    printf("%s %-24s top1=%d/%d (steps: cpp %d, ref %d)\n",
                           a.top1_match == a.top1_total && n_steps == ref_steps ? "[PASS]" : "[FAIL]", "llm_argmax",
                           a.top1_match, a.top1_total, n_steps, ref_steps);
                    (a.top1_match == a.top1_total && n_steps == ref_steps) ? t.pass++ : t.fail++;
                }
                free(ids);
                free(logits);
            }
        }
    }

    // ---- end to end ----
    {
        const char* lang = std::getenv("CRISPASR_COHERE_V2_REF_LANG");
        const char* mode = std::getenv("CRISPASR_COHERE_V2_REF_MODE");
        cohere_v2_result* r = cohere_v2_transcribe_ex(ctx, samples.data(), (int)samples.size(), lang ? lang : "en",
                                                      mode ? mode : "verbatim");
        const std::string want = ref.meta("generated_text");
        const std::string got = r ? r->text : "";
        const bool same = !want.empty() && got == want;
        printf("%s %-24s %s\n", same ? "[PASS]" : "[FAIL]", "text", same ? "identical to reference" : "");
        if (!same)
            printf("       ref: %s\n       cpp: %s\n", want.c_str(), got.c_str());
        same ? t.pass++ : t.fail++;
        cohere_v2_result_free(r);
    }

    printf("cohere_v2: %d pass, %d fail, %d skip\n", t.pass, t.fail, t.skip);
    cohere_v2_free(ctx);
    return t.fail;
}

} // namespace cohere_v2_diff
