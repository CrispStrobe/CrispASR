#include "nemotron_fa_tokenizer_gguf.h"

#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"
#include <sentencepiece_processor.h>

#include <cstring>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int proto_bytes = 632302;
constexpr int pinned_blank = 23862;
constexpr const char* spacing_piece = "\xe2\x96\x81";

bool include_proto(const char* name, void*) {
    return std::strcmp(name, "tokenizer.model_proto") == 0;
}

struct proto_storage {
    ggml_backend_t cpu = nullptr;
    core_gguf::WeightLoad weights;

    ~proto_storage() {
        core_gguf::free_weights(weights);
        if (cpu)
            ggml_backend_free(cpu);
    }
};

} // namespace

struct gguf_unit_tokenizer::impl {
    sentencepiece::SentencePieceProcessor sp;
    int spacing = -1;
};

gguf_unit_tokenizer::gguf_unit_tokenizer() = default;
gguf_unit_tokenizer::~gguf_unit_tokenizer() = default;

bool gguf_unit_tokenizer::load(const char* path, std::string& error) {
    data_.reset();
    error.clear();
    if (!path || !*path) {
        error = "invalid tokenizer GGUF path";
        return false;
    }
    auto* metadata = core_gguf::open_metadata(path);
    if (!metadata) {
        error = "cannot read tokenizer GGUF metadata";
        return false;
    }
    const auto arch = core_gguf::kv_str(metadata, "general.architecture", "");
    const auto rev = core_gguf::kv_str(metadata, "nemotron-fa-reference.source_revision", "");
    const auto blank = core_gguf::kv_u32(metadata, "nemotron-fa-reference.blank_id", 0);
    const auto vocab = core_gguf::kv_u32(metadata, "nemotron-fa-reference.ctc_vocab_size", 0);
    core_gguf::free_metadata(metadata);
    if (arch != "nemotron-fa-reference" || rev != "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1" || blank != pinned_blank ||
        vocab != pinned_blank + 1) {
        error = "unsupported reference tokenizer metadata";
        return false;
    }

    proto_storage storage;
    storage.cpu = core_cpu_backend::init();
    if (!storage.cpu || !core_gguf::load_weights_filtered(path, storage.cpu, include_proto, nullptr,
                                                          "nemotron-fa-tokenizer", storage.weights)) {
        error = "cannot load SentencePiece tensor";
        return false;
    }
    const auto it = storage.weights.tensors.find("tokenizer.model_proto");
    auto* t = it == storage.weights.tensors.end() ? nullptr : it->second;
    if (!t || t->type != GGML_TYPE_I8 || !t->data || !ggml_is_contiguous(t) || t->ne[0] != proto_bytes ||
        ggml_nelements(t) != proto_bytes || ggml_nbytes(t) != proto_bytes) {
        error = "invalid SentencePiece tensor shape or type";
        return false;
    }
    std::string proto(proto_bytes, '\0');
    ggml_backend_tensor_get(t, proto.data(), 0, proto.size());
    auto tokenizer = std::make_unique<impl>();
    const auto status = tokenizer->sp.LoadFromSerializedProto(proto);
    if (!status.ok()) {
        error = "cannot parse SentencePiece model: " + status.ToString();
        return false;
    }
    tokenizer->spacing = tokenizer->sp.PieceToId(spacing_piece);
    const int unknown = tokenizer->sp.unk_id();
    if (tokenizer->sp.GetPieceSize() != pinned_blank || unknown < 0 || unknown >= pinned_blank ||
        tokenizer->spacing < 0 || tokenizer->spacing >= pinned_blank || tokenizer->spacing == unknown ||
        tokenizer->sp.IdToPiece(tokenizer->spacing) != spacing_piece) {
        error = "invalid SentencePiece vocabulary/blank/spacing contract";
        return false;
    }
    data_ = std::move(tokenizer);
    return true;
}

int gguf_unit_tokenizer::piece_count() const {
    return data_ ? data_->sp.GetPieceSize() : -1;
}

int gguf_unit_tokenizer::unknown_id() const {
    return data_ ? data_->sp.unk_id() : -1;
}

int gguf_unit_tokenizer::spacing_id() const {
    return data_ ? data_->spacing : -1;
}

bool gguf_unit_tokenizer::encode(const std::string& text, std::vector<int>& ids) const {
    ids.clear();
    return data_ && data_->sp.Encode(text, &ids).ok();
}

} // namespace nemotron_fa
