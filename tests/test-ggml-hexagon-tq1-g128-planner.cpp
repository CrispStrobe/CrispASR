// Compile with the patched htp-kparams.cpp and link to the matching ggml-base. FastRPC is replaced only at the hardware capability boundary.
#include "ggml-hexagon/htp-kparams.h"

#include <cstdio>

int opt_mm_select = 2;
int opt_fa_select = 2;
int opt_fa_split = 0;
int opt_li_select = 2;
int opt_gdn_select = 2;
int opt_ssm_select = 2;
int opt_ar_select = 2;
int opt_ar_scatter = 0;
int opt_verbose = 0;
int opt_rt_repack = 1;
int opt_arch = 73;
bool opt_dma64 = false;

struct ggml_hexagon_session {
    bool packed = false;
    uint32_t devices = 1;
    size_t scratch = 37376;
};

const char * htp_session_name(const ggml_hexagon_session *) { return "test"; }
size_t htp_session_vtcm_size(const ggml_hexagon_session * sess) { return sess->scratch; }
uint32_t htp_session_n_hvx(const ggml_hexagon_session *) { return 3; }
uint32_t htp_session_n_hmx(const ggml_hexagon_session *) { return 1; }
uint32_t htp_session_mdev_count(const ggml_hexagon_session * sess) { return sess->devices; }
bool htp_session_tq1_g128(const ggml_hexagon_session * sess) { return sess->packed; }

#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main() {
    const ggml_init_params init = {64 * ggml_tensor_overhead(), nullptr, true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(init), ggml_free);
    CHECK(ctx);
    ggml_hexagon_session sess;
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ1_G128, 4096, 1024);
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4096, 65);
    auto * projection = ggml_mul_mat(ctx.get(), weights, input);
    htp_mm_kernel_params params{};
    CHECK(!htp_kparams_check(&sess, projection));
    sess.packed = true;
    CHECK(htp_kparams_check(&sess, projection));
    CHECK(htp_kparams_solve(&sess, projection, &params));
    CHECK(params.kernel_type == HTP_MM_KERNEL_HVX_TQ1_G128 && params.n_hmx == 0 &&
          params.n_hvx == 3 && params.vtcm_size == 37376);
    htp_opnode plain_node(HTP_OP_MUL_MAT, projection);
    CHECK(htp_kparams_solve(&sess, plain_node));
    CHECK(plain_node.kparams<htp_mm_kernel_params>()->kernel_type == HTP_MM_KERNEL_HVX_TQ1_G128);
    CHECK(!htp_kparams_solve_matmul_add(&sess, weights, input, projection, projection, &params));
    CHECK(!htp_kparams_solve_mmnx(&sess, weights, input, 2, &params));
    CHECK(!htp_is_tiled_weight_type(weights->type));

    auto * pointwise_weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ1_G128, 1024, 2048);
    auto * frames = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1024, 9);
    auto * reshape = ggml_reshape_2d(ctx.get(), pointwise_weights, 1024, 2048);
    auto * pointwise = ggml_mul_mat(ctx.get(), reshape, frames);
    CHECK(ggml_is_view(reshape) && reshape->view_offs == 0);
    CHECK(htp_kparams_check(&sess, pointwise));
    htp_opnode pointwise_node(HTP_OP_MUL_MAT, pointwise);
    CHECK(htp_kparams_solve(&sess, pointwise_node));
    auto * slice = ggml_view_2d(ctx.get(), pointwise_weights, 1024, 1024,
                               pointwise_weights->nb[1], pointwise_weights->nb[1]);
    CHECK(!htp_kparams_check(&sess, ggml_mul_mat(ctx.get(), slice, frames)));
    auto * full_view = ggml_view_2d(ctx.get(), pointwise_weights, 1024, 2048, pointwise_weights->nb[1], 0);
    CHECK(!htp_kparams_check(&sess, ggml_mul_mat(ctx.get(), full_view, frames)));

    sess.scratch = 4671;
    CHECK(!htp_kparams_check(&sess, projection));
    sess.scratch = 4672;
    sess.devices = 2;
    CHECK(!htp_kparams_check(&sess, projection));
    sess.devices = 1;
    opt_mm_select = 0;
    CHECK(!htp_kparams_check(&sess, projection));
    opt_mm_select = 2;
    input->nb[1] += sizeof(float);
    CHECK(!htp_kparams_check(&sess, projection));
    std::puts("Packed Hexagon planner gates capability, reshapes, strides, fusion and scratch");
    return 0;
}
