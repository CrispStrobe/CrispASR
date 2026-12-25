#ifndef CRISPASR_H
#define CRISPASR_H

#include "ggml.h"
#include "ggml-cpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __GNUC__
#define CRISPASR_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#define CRISPASR_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#define CRISPASR_DEPRECATED(func, hint) func
#endif

#ifdef CRISPASR_SHARED
#ifdef _WIN32
#ifdef CRISPASR_BUILD
#define CRISPASR_API __declspec(dllexport)
#else
#define CRISPASR_API __declspec(dllimport)
#endif
#else
#define CRISPASR_API __attribute__((visibility("default")))
#endif
#else
#define CRISPASR_API
#endif

#define CRISPASR_SAMPLE_RATE 16000
#define CRISPASR_N_FFT 400
#define CRISPASR_HOP_LENGTH 160
#define CRISPASR_CHUNK_SIZE 30

#ifdef __cplusplus
extern "C" {
#endif

//
// C interface
//
// The following interface is thread-safe as long as the sample whisper_context is not used by multiple threads
// concurrently.
//
// Basic usage:
//
//     #include "crispasr.h"
//
//     ...
//
//     whisper_context_params cparams = whisper_context_default_params();
//
//     struct whisper_context * ctx = whisper_init_from_file_with_params("/path/to/ggml-base.en.bin", cparams);
//
//     if (whisper_full(ctx, wparams, pcmf32.data(), pcmf32.size()) != 0) {
//         fprintf(stderr, "failed to process audio\n");
//         return 7;
//     }
//
//     const int n_segments = whisper_full_n_segments(ctx);
//     for (int i = 0; i < n_segments; ++i) {
//         const char * text = whisper_full_get_segment_text(ctx, i);
//         printf("%s", text);
//     }
//
//     whisper_free(ctx);
//
//     ...
//
// This is a demonstration of the most straightforward usage of the library.
// "pcmf32" contains the RAW audio data in 32-bit floating point format.
//
// The interface also allows for more fine-grained control over the computation, but it requires a deeper
// understanding of how the model works.
//

struct whisper_context;
struct whisper_state;
struct whisper_full_params;
struct crispasr_session;
struct crispasr_session_result;

typedef int32_t whisper_pos;
typedef int32_t whisper_token;
typedef int32_t whisper_seq_id;

enum whisper_alignment_heads_preset {
    CRISPASR_AHEADS_NONE,
    CRISPASR_AHEADS_N_TOP_MOST, // All heads from the N-top-most text-layers
    CRISPASR_AHEADS_CUSTOM,
    CRISPASR_AHEADS_TINY_EN,
    CRISPASR_AHEADS_TINY,
    CRISPASR_AHEADS_BASE_EN,
    CRISPASR_AHEADS_BASE,
    CRISPASR_AHEADS_SMALL_EN,
    CRISPASR_AHEADS_SMALL,
    CRISPASR_AHEADS_MEDIUM_EN,
    CRISPASR_AHEADS_MEDIUM,
    CRISPASR_AHEADS_LARGE_V1,
    CRISPASR_AHEADS_LARGE_V2,
    CRISPASR_AHEADS_LARGE_V3,
    CRISPASR_AHEADS_LARGE_V3_TURBO,
};

typedef struct whisper_ahead {
    int n_text_layer;
    int n_head;
} whisper_ahead;

typedef struct whisper_aheads {
    size_t n_heads;
    const whisper_ahead* heads;
} whisper_aheads;

struct whisper_context_params {
    bool use_gpu;
    bool flash_attn;
    int gpu_device; // CUDA device

    // [EXPERIMENTAL] Token-level timestamps with DTW
    bool dtw_token_timestamps;
    enum whisper_alignment_heads_preset dtw_aheads_preset;

    int dtw_n_top;
    struct whisper_aheads dtw_aheads;

    size_t dtw_mem_size; // TODO: remove
};

typedef struct whisper_token_data {
    whisper_token id;  // token id
    whisper_token tid; // forced timestamp token id

    float p;     // probability of the token
    float plog;  // log probability of the token
    float pt;    // probability of the timestamp token
    float ptsum; // sum of probabilities of all timestamp tokens

    // token-level timestamp data
    // do not use if you haven't computed token-level timestamps
    int64_t t0; // start time of the token
    int64_t t1; //   end time of the token

    // [EXPERIMENTAL] Token-level timestamps with DTW
    // do not use if you haven't computed token-level timestamps with dtw
    // Roughly corresponds to the moment in audio in which the token was output
    int64_t t_dtw;

    float vlen; // voice length of the token
} whisper_token_data;

// Top-N alternative candidate for a sampled token. Populated when
// wparams.alt_n > 0 (greedy decode only). The `p` is the softmax
// probability at the same decode step the chosen token came from.
// Surfaced via whisper_full_get_token_alt_* and the session-result
// crispasr_session_result_word_alt_* accessors so consumers can build
// tap-to-pick UIs for ambiguous words (Whisper's first-choice token
// is often plausible but wrong for proper nouns / technical jargon).
typedef struct whisper_alt_token {
    whisper_token id; // alternate candidate token id
    float p;          // probability at the same decode step in [0, 1]
} whisper_alt_token;

typedef struct whisper_model_loader {
    void* context;

    size_t (*read)(void* ctx, void* output, size_t read_size);
    bool (*eof)(void* ctx);
    void (*close)(void* ctx);
} whisper_model_loader;

// grammar element type
enum whisper_gretype {
    // end of rule definition
    CRISPASR_GRETYPE_END = 0,

    // start of alternate definition for rule
    CRISPASR_GRETYPE_ALT = 1,

    // non-terminal element: reference to rule
    CRISPASR_GRETYPE_RULE_REF = 2,

    // terminal element: character (code point)
    CRISPASR_GRETYPE_CHAR = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    CRISPASR_GRETYPE_CHAR_NOT = 4,

    // modifies a preceding CRISPASR_GRETYPE_CHAR or LLAMA_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    CRISPASR_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding CRISPASR_GRETYPE_CHAR or
    // CRISPASR_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    CRISPASR_GRETYPE_CHAR_ALT = 6,
};

typedef struct whisper_grammar_element {
    enum whisper_gretype type;
    uint32_t value; // Unicode code point or rule ID
} whisper_grammar_element;

typedef struct whisper_vad_params {
    float threshold;             // Probability threshold to consider as speech.
    int min_speech_duration_ms;  // Min duration for a valid speech segment.
    int min_silence_duration_ms; // Min silence duration to consider speech as ended.
    float max_speech_duration_s; // Max duration of a speech segment before forcing a new segment.
    int speech_pad_ms;           // Padding added before and after speech segments.
    float samples_overlap;       // Overlap in seconds when copying audio samples from speech segment.
} whisper_vad_params;

CRISPASR_API const char* whisper_version(void);

// Various functions for loading a ggml whisper model.
// Allocate (almost) all memory needed for the model.
// Return NULL on failure
CRISPASR_API struct whisper_context* whisper_init_from_file_with_params(const char* path_model,
                                                                        struct whisper_context_params params);
CRISPASR_API struct whisper_context* whisper_init_from_buffer_with_params(void* buffer, size_t buffer_size,
                                                                          struct whisper_context_params params);
CRISPASR_API struct whisper_context* whisper_init_with_params(struct whisper_model_loader* loader,
                                                              struct whisper_context_params params);

// These are the same as the above, but the internal state of the context is not allocated automatically
// It is the responsibility of the caller to allocate the state using whisper_init_state() (#523)
CRISPASR_API struct whisper_context* whisper_init_from_file_with_params_no_state(const char* path_model,
                                                                                 struct whisper_context_params params);
CRISPASR_API struct whisper_context* whisper_init_from_buffer_with_params_no_state(
    void* buffer, size_t buffer_size, struct whisper_context_params params);
CRISPASR_API struct whisper_context* whisper_init_with_params_no_state(struct whisper_model_loader* loader,
                                                                       struct whisper_context_params params);

CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init_from_file(const char* path_model),
                    "use whisper_init_from_file_with_params instead");
CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init_from_buffer(void* buffer, size_t buffer_size),
                    "use whisper_init_from_buffer_with_params instead");
CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init(struct whisper_model_loader* loader),
                    "use whisper_init_with_params instead");
CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init_from_file_no_state(const char* path_model),
                    "use whisper_init_from_file_with_params_no_state instead");
CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init_from_buffer_no_state(void* buffer,
                                                                                           size_t buffer_size),
                    "use whisper_init_from_buffer_with_params_no_state instead");
CRISPASR_DEPRECATED(CRISPASR_API struct whisper_context* whisper_init_no_state(struct whisper_model_loader* loader),
                    "use whisper_init_with_params_no_state instead");

CRISPASR_API struct whisper_state* whisper_init_state(struct whisper_context* ctx);

// Given a context, enable use of OpenVINO for encode inference.
// model_path: Optional path to OpenVINO encoder IR model. If set to nullptr,
//                      the path will be generated from the ggml model path that was passed
//                      in to whisper_init_from_file. For example, if 'path_model' was
//                      "/path/to/ggml-base.en.bin", then OpenVINO IR model path will be
//                      assumed to be "/path/to/ggml-base.en-encoder-openvino.xml".
// device: OpenVINO device to run inference on ("CPU", "GPU", etc.)
// cache_dir: Optional cache directory that can speed up init time, especially for
//                     GPU, by caching compiled 'blobs' there.
//                     Set to nullptr if not used.
// Returns 0 on success. If OpenVINO is not enabled in build, this simply returns 1.
CRISPASR_API int whisper_ctx_init_openvino_encoder_with_state(struct whisper_context* ctx, struct whisper_state* state,
                                                              const char* model_path, const char* device,
                                                              const char* cache_dir);

CRISPASR_API int whisper_ctx_init_openvino_encoder(struct whisper_context* ctx, const char* model_path,
                                                   const char* device, const char* cache_dir);

// Frees all allocated memory
CRISPASR_API void whisper_free(struct whisper_context* ctx);
CRISPASR_API void whisper_free_state(struct whisper_state* state);
CRISPASR_API void whisper_free_params(struct whisper_full_params* params);
CRISPASR_API void whisper_free_context_params(struct whisper_context_params* params);

// Convert RAW PCM audio to log mel spectrogram.
// The resulting spectrogram is stored inside the default state of the provided whisper context.
// Returns 0 on success
CRISPASR_API int whisper_pcm_to_mel(struct whisper_context* ctx, const float* samples, int n_samples, int n_threads);

CRISPASR_API int whisper_pcm_to_mel_with_state(struct whisper_context* ctx, struct whisper_state* state,
                                               const float* samples, int n_samples, int n_threads);

// This can be used to set a custom log mel spectrogram inside the default state of the provided whisper context.
// Use this instead of whisper_pcm_to_mel() if you want to provide your own log mel spectrogram.
// n_mel must be 80
// Returns 0 on success
CRISPASR_API int whisper_set_mel(struct whisper_context* ctx, const float* data, int n_len, int n_mel);

CRISPASR_API int whisper_set_mel_with_state(struct whisper_context* ctx, struct whisper_state* state, const float* data,
                                            int n_len, int n_mel);

// Run the Whisper encoder on the log mel spectrogram stored inside the default state in the provided whisper context.
// Make sure to call whisper_pcm_to_mel() or whisper_set_mel() first.
// offset can be used to specify the offset of the first frame in the spectrogram.
// Returns 0 on success
CRISPASR_API int whisper_encode(struct whisper_context* ctx, int offset, int n_threads);

CRISPASR_API int whisper_encode_with_state(struct whisper_context* ctx, struct whisper_state* state, int offset,
                                           int n_threads);

// Run the Whisper decoder to obtain the logits and probabilities for the next token.
// Make sure to call whisper_encode() first.
// tokens + n_tokens is the provided context for the decoder.
// n_past is the number of tokens to use from previous decoder calls.
// Returns 0 on success
// TODO: add support for multiple decoders
CRISPASR_API int whisper_decode(struct whisper_context* ctx, const whisper_token* tokens, int n_tokens, int n_past,
                                int n_threads);

CRISPASR_API int whisper_decode_with_state(struct whisper_context* ctx, struct whisper_state* state,
                                           const whisper_token* tokens, int n_tokens, int n_past, int n_threads);

// Convert the provided text into tokens.
// The tokens pointer must be large enough to hold the resulting tokens.
// Returns the number of tokens on success, no more than n_max_tokens
// Returns a negative number on failure - the number of tokens that would have been returned
// TODO: not sure if correct
CRISPASR_API int whisper_tokenize(struct whisper_context* ctx, const char* text, whisper_token* tokens,
                                  int n_max_tokens);

// Return the number of tokens in the provided text
// Equivalent to: -whisper_tokenize(ctx, text, NULL, 0)
int whisper_token_count(struct whisper_context* ctx, const char* text);

// Largest language id (i.e. number of available languages - 1)
CRISPASR_API int whisper_lang_max_id(void);

// Return the id of the specified language, returns -1 if not found
// Examples:
//   "de" -> 2
//   "german" -> 2
CRISPASR_API int whisper_lang_id(const char* lang);

// Return the short string of the specified language id (e.g. 2 -> "de"), returns nullptr if not found
CRISPASR_API const char* whisper_lang_str(int id);

// Return the short string of the specified language name (e.g. 2 -> "german"), returns nullptr if not found
CRISPASR_API const char* whisper_lang_str_full(int id);

// Use mel data at offset_ms to try and auto-detect the spoken language
// Make sure to call whisper_pcm_to_mel() or whisper_set_mel() first
// Returns the top language id or negative on failure
// If not null, fills the lang_probs array with the probabilities of all languages
// The array must be whisper_lang_max_id() + 1 in size
// ref: https://github.com/openai/whisper/blob/main/whisper/decoding.py#L18-L69
CRISPASR_API int whisper_lang_auto_detect(struct whisper_context* ctx, int offset_ms, int n_threads, float* lang_probs);

CRISPASR_API int whisper_lang_auto_detect_with_state(struct whisper_context* ctx, struct whisper_state* state,
                                                     int offset_ms, int n_threads, float* lang_probs);

CRISPASR_API int whisper_n_len(struct whisper_context* ctx);            // mel length
CRISPASR_API int whisper_n_len_from_state(struct whisper_state* state); // mel length
CRISPASR_API int whisper_n_vocab(struct whisper_context* ctx);
CRISPASR_API int whisper_n_text_ctx(struct whisper_context* ctx);
CRISPASR_API int whisper_n_audio_ctx(struct whisper_context* ctx);
CRISPASR_API int whisper_is_multilingual(struct whisper_context* ctx);
// Tiron (#295): 1 if the loaded model has <|speakerN|> tokens.
CRISPASR_API int whisper_has_speaker_tokens(struct whisper_context* ctx);

CRISPASR_API int whisper_model_n_vocab(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_audio_ctx(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_audio_state(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_audio_head(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_audio_layer(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_text_ctx(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_text_state(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_text_head(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_text_layer(struct whisper_context* ctx);
CRISPASR_API int whisper_model_n_mels(struct whisper_context* ctx);
CRISPASR_API int whisper_model_ftype(struct whisper_context* ctx);
CRISPASR_API int whisper_model_type(struct whisper_context* ctx);

// Token logits obtained from the last call to whisper_decode()
// The logits for the last token are stored in the last row
// Rows: n_tokens
// Cols: n_vocab
CRISPASR_API float* whisper_get_logits(struct whisper_context* ctx);
CRISPASR_API float* whisper_get_logits_from_state(struct whisper_state* state);

// Token Id -> String. Uses the vocabulary in the provided context
CRISPASR_API const char* whisper_token_to_str(struct whisper_context* ctx, whisper_token token);
CRISPASR_API const char* whisper_model_type_readable(struct whisper_context* ctx);


// Special tokens
CRISPASR_API whisper_token whisper_token_eot(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_sot(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_solm(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_prev(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_nosp(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_not(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_beg(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_lang(struct whisper_context* ctx, int lang_id);

// Task tokens
CRISPASR_API whisper_token whisper_token_translate(struct whisper_context* ctx);
CRISPASR_API whisper_token whisper_token_transcribe(struct whisper_context* ctx);

// Performance information from the default state.
struct whisper_timings {
    float sample_ms;
    float encode_ms;
    float decode_ms;
    float batchd_ms;
    float prompt_ms;
};
CRISPASR_API struct whisper_timings* whisper_get_timings(struct whisper_context* ctx);
CRISPASR_API void whisper_print_timings(struct whisper_context* ctx);
CRISPASR_API void whisper_reset_timings(struct whisper_context* ctx);

// Print system information
CRISPASR_API const char* whisper_print_system_info(void);

////////////////////////////////////////////////////////////////////////////

// Available sampling strategies
enum whisper_sampling_strategy {
    CRISPASR_SAMPLING_GREEDY,      // similar to OpenAI's GreedyDecoder
    CRISPASR_SAMPLING_BEAM_SEARCH, // similar to OpenAI's BeamSearchDecoder
};

// Text segment callback
// Called on every newly generated text segment
// Use the whisper_full_...() functions to obtain the text segments
typedef void (*whisper_new_segment_callback)(struct whisper_context* ctx, struct whisper_state* state, int n_new,
                                             void* user_data);

// Progress callback
typedef void (*whisper_progress_callback)(struct whisper_context* ctx, struct whisper_state* state, int progress,
                                          void* user_data);

// Encoder begin callback
// If not NULL, called before the encoder starts
// If it returns false, the computation is aborted
typedef bool (*whisper_encoder_begin_callback)(struct whisper_context* ctx, struct whisper_state* state,
                                               void* user_data);

// Logits filter callback
// Can be used to modify the logits before sampling
// If not NULL, called after applying temperature to logits
typedef void (*whisper_logits_filter_callback)(struct whisper_context* ctx, struct whisper_state* state,
                                               const whisper_token_data* tokens, int n_tokens, float* logits,
                                               void* user_data);

// Parameters for the whisper_full() function
// If you change the order or add new parameters, make sure to update the default values in crispasr:
// whisper_full_default_params()
struct whisper_full_params {
    enum whisper_sampling_strategy strategy;

    int n_threads;
    int n_max_text_ctx; // max tokens to use from past text as prompt for the decoder
    int offset_ms;      // start offset in ms
    int duration_ms;    // audio duration to process in ms

    bool translate;
    bool no_context;       // do not use past transcription (if any) as initial prompt for the decoder
    bool no_timestamps;    // do not generate timestamps
    bool single_segment;   // force single segment output (useful for streaming)
    bool print_special;    // print special tokens (e.g. <SOT>, <EOT>, <BEG>, etc.)
    bool print_progress;   // print progress information
    bool print_realtime;   // print results from within crispasr (avoid it, use callback instead)
    bool print_timestamps; // print timestamps for each text segment when printing realtime

    // [EXPERIMENTAL] token-level timestamps
    bool token_timestamps; // enable token-level timestamps
    float thold_pt;        // timestamp token probability threshold (~0.01)
    float thold_ptsum;     // timestamp token sum probability threshold (~0.01)
    int max_len;           // max segment length in characters
    bool split_on_word;    // split on word rather than on token (when used with max_len)
    int max_tokens;        // max tokens per segment (0 = no limit)

    // [EXPERIMENTAL] speed-up techniques
    // note: these can significantly reduce the quality of the output
    bool debug_mode; // enable debug_mode provides extra info (eg. Dump log_mel)
    int audio_ctx;   // overwrite the audio context size (0 = use default)

    // [EXPERIMENTAL] [TDRZ] tinydiarize
    bool tdrz_enable; // enable tinydiarize speaker turn detection

    // A regular expression that matches tokens to suppress
    const char* suppress_regex;

    // tokens to provide to the whisper decoder as initial prompt
    // these are prepended to any existing text context from a previous call
    // use whisper_tokenize() to convert text to tokens
    // maximum of whisper_n_text_ctx()/2 tokens are used (typically 224)
    const char* initial_prompt;
    bool
        carry_initial_prompt; // if true, always prepend initial_prompt to every decode window (may reduce conditioning on previous text)
    const whisper_token* prompt_tokens;
    int prompt_n_tokens;

    // for auto-detection, set to nullptr, "" or "auto"
    const char* language;
    bool detect_language;

    // common decoding parameters:
    bool
        suppress_blank; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L89
    bool
        suppress_nst; // non-speech tokens, ref: https://github.com/openai/whisper/blob/7858aa9c08d98f75575035ecd6481f462d66ca27/whisper/tokenizer.py#L224-L253

    float temperature; // initial decoding temperature, ref: https://ai.stackexchange.com/a/32478
    float
        max_initial_ts; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L97
    float
        length_penalty; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L267

    // fallback parameters
    // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L274-L278
    float temperature_inc;
    float entropy_thold; // similar to OpenAI's "compression_ratio_threshold"
    float logprob_thold;
    float no_speech_thold;

    struct {
        int best_of; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L264
    } greedy;

    struct {
        int beam_size; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L265

        float patience; // TODO: not implemented, ref: https://arxiv.org/pdf/2204.05424.pdf
    } beam_search;

    // called for every newly generated text segment
    whisper_new_segment_callback new_segment_callback;
    void* new_segment_callback_user_data;

    // called on each progress update
    whisper_progress_callback progress_callback;
    void* progress_callback_user_data;

    // called each time before the encoder starts
    whisper_encoder_begin_callback encoder_begin_callback;
    void* encoder_begin_callback_user_data;

    // called each time before ggml computation starts
    ggml_abort_callback abort_callback;
    void* abort_callback_user_data;

    // called by each decoder to filter obtained logits
    whisper_logits_filter_callback logits_filter_callback;
    void* logits_filter_callback_user_data;

    const whisper_grammar_element** grammar_rules;
    size_t n_grammar_rules;
    size_t i_start_rule;
    float grammar_penalty;

    // Voice Activity Detection (VAD) params
    bool vad;                   // Enable VAD
    const char* vad_model_path; // Path to VAD model

    whisper_vad_params vad_params;

    // Capture top-N alternative-candidate tokens at each greedy-sampled
    // step. 0 (default) = off. Beam-search siblings are not captured —
    // they're conditional on the beam, not greedy alternatives.
    int alt_n;

    // With a grammar: forbid end-of-text until the grammar can be complete.
    // Upstream whisper.cpp ships this check commented out, so a constrained
    // decode may stop mid-phrase ("knight to f" for "knight to f3"). Off by
    // default: existing grammar users see no change.
    bool grammar_strict;
};

// NOTE: this function allocates memory, and it is the responsibility of the caller to free the pointer - see whisper_free_context_params & whisper_free_params()
CRISPASR_API struct whisper_context_params* whisper_context_default_params_by_ref(void);
CRISPASR_API struct whisper_context_params whisper_context_default_params(void);

CRISPASR_API struct whisper_full_params* whisper_full_default_params_by_ref(enum whisper_sampling_strategy strategy);
CRISPASR_API struct whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy strategy);

// Pointer-arg wrappers for FFI bindings (Dart, etc.) — see crispasr.cpp.
// Use these instead of the by-value variants when the binding cannot
// reliably marshal a large struct across the C ABI on every target.
CRISPASR_API struct whisper_context* whisper_init_from_file_with_params_by_ref(const char* path_model,
                                                                               struct whisper_context_params* params);
CRISPASR_API struct whisper_context* whisper_init_from_file_with_params_no_state_by_ref(
    const char* path_model, struct whisper_context_params* params);
// Scores candidate transcripts of one piece of audio: for each of `texts`,
// log P(text | audio) summed over the text's tokens and end-of-text, with the
// decoder teacher-forced (no sampling). The audio is encoded once. Picking the
// best-scoring candidate avoids the greedy commitment of grammar-constrained
// decoding, which must choose a token before seeing the rest of the phrase.
// `language` may be null (English). Returns 0 on success; out_logprobs gets
// one value per text (-INFINITY for a text that does not fit the context) and
// out_n_tokens (nullable) the number of tokens each sum covers, text tokens
// plus end-of-text: divide by it to compare texts of different length, since
// a sum of log-probabilities favours shorter texts. The shared prompt is
// decoded once; each candidate costs only its own tokens.
// `initial_prompt` (nullable) is previous text that primes the vocabulary,
// e.g. a few example phrases in the expected style.
// Each candidate token is one small decoder step, so on a busy CPU fewer
// threads are faster: ggml's workers stall on every per-op barrier (measured
// on a loaded 4-core box, whisper tiny: 345 ms/step at 4 threads, 18 ms at 2).
// All candidates are decoded in one batch as a prefix tree when they fit the
// context (CRISPASR_WHISPER_SCORE_SEQUENTIAL=1: one token per decoder call).
// Set CRISPASR_WHISPER_SCORE_PROFILE=1 to print where the time goes.
CRISPASR_API int whisper_score_texts(struct whisper_context* ctx, const float* samples, int n_samples,
                                     const char* language, const char* initial_prompt, const char** texts, int n_texts,
                                     float* out_logprobs, int* out_n_tokens, int n_threads);

CRISPASR_API int whisper_full_by_ref(struct whisper_context* ctx, struct whisper_full_params* params,
                                     const float* samples, int n_samples);
CRISPASR_API void crispasr_params_set_max_tokens(struct whisper_full_params* p, int n);
CRISPASR_API void crispasr_params_set_temperature(struct whisper_full_params* p, float t);

// Unified session decode / sampling controls.
// set_temperature: rc=-2 = no backend supports runtime temperature (soft no-op).
// set_tts_seed:    rc=-2 = no TTS backend supports runtime reseeding (soft no-op).
// max_new_tokens <= 0 clears the cap override; frequency_penalty <= 0 disables it.
CRISPASR_API int crispasr_session_set_temperature(struct crispasr_session* s, float temperature, uint64_t seed);
CRISPASR_API int crispasr_session_set_tts_seed(struct crispasr_session* s, uint64_t seed);
CRISPASR_API int crispasr_session_set_tts_steps(struct crispasr_session* s, int steps);
CRISPASR_API int crispasr_session_set_tts_cfg_scale(struct crispasr_session* s, float scale);
CRISPASR_API int crispasr_session_set_max_new_tokens(struct crispasr_session* s, int n);
// Auto-chunking controls for long audio (issue #574).
// enabled: 1 = enable, 0 = disable, < 0 = reset to default / env var.
// chunk_seconds: > 0 sets chunk window in seconds; <= 0 resets to default (30 s; voxtral 120 s).
CRISPASR_API int crispasr_session_set_autochunk(struct crispasr_session* s, int enabled, int chunk_seconds);
// Piece-proportional token budget for chunked audio (issue #574).
// rate > 0: each piece gets max(minimum, round(rate * piece_duration_seconds)).
// If an explicit flat cap was set via crispasr_session_set_max_new_tokens, it acts as an upper ceiling.
// rate <= 0 disables dynamic token budgets.
CRISPASR_API int crispasr_session_set_max_new_tokens_per_second(struct crispasr_session* s, float rate, int minimum);
CRISPASR_API int crispasr_session_set_frequency_penalty(struct crispasr_session* s, float penalty);
CRISPASR_API int crispasr_session_set_top_p(struct crispasr_session* s, float top_p);
CRISPASR_API int crispasr_session_set_min_p(struct crispasr_session* s, float min_p);
CRISPASR_API int crispasr_session_set_repetition_penalty(struct crispasr_session* s, float r);
CRISPASR_API int crispasr_session_set_top_k(struct crispasr_session* s, int top_k);
CRISPASR_API int crispasr_session_set_do_sample(struct crispasr_session* s, int enable);
CRISPASR_API int crispasr_session_set_tts_num_candidates(struct crispasr_session* s, int n);
CRISPASR_API int crispasr_session_set_cfg_weight(struct crispasr_session* s, float cfg_weight);
CRISPASR_API int crispasr_session_set_tts_noise_temp(struct crispasr_session* s, float noise_temp);
CRISPASR_API int crispasr_session_set_exaggeration(struct crispasr_session* s, float exaggeration);
CRISPASR_API int crispasr_session_set_max_speech_tokens(struct crispasr_session* s, int n);
// Issue #360: the floor counterpart to set_max_speech_tokens. UNITS are the
// backend's own AR decode step — NOT samples, NOT milliseconds. Today only the
// MOSS TTS backends consume it, where one unit is an audio-codec frame at
// sampling_rate / downsample_rate (24000 / 1920 = 12.5 Hz on the shipped
// models), i.e. 80 ms per frame, so n = 25 floors the output at ~2 s. It works
// by masking the audio-end token until n frames exist, so it bounds the decode
// rather than padding the result. Other backends return -2.
CRISPASR_API int crispasr_session_set_min_speech_tokens(struct crispasr_session* s, int n);
CRISPASR_API int crispasr_session_set_length_scale(struct crispasr_session* s, float scale);
// G2P dict source: "olaph" (MIT), "open-dict" (CC-BY-SA), or file path.
CRISPASR_API int crispasr_session_set_g2p_dict(struct crispasr_session* s, const char* source);
CRISPASR_API int crispasr_session_set_best_of(struct crispasr_session* s, int n);
CRISPASR_API int crispasr_session_set_beam_size(struct crispasr_session* s, int n);
CRISPASR_API int crispasr_session_set_return_logits(struct crispasr_session* s, int enable);
CRISPASR_API int crispasr_session_set_grammar_text(struct crispasr_session* s, const char* gbnf_text,
                                                   const char* root_rule, float penalty);
// No end-of-text until the grammar is complete (whisper; off by default).
CRISPASR_API int crispasr_session_set_grammar_strict(struct crispasr_session* s, int strict);
// log P(text | audio) for each candidate text, teacher-forced (whisper only; -10 otherwise).
CRISPASR_API int crispasr_session_score_texts(struct crispasr_session* s, const float* pcm, int n_samples,
                                              const char* language, const char* initial_prompt, const char** texts,
                                              int n_texts, float* out_logprobs, int* out_n_tokens);
CRISPASR_API int crispasr_session_set_fallback_thresholds(struct crispasr_session* s, float entropy_thold,
                                                          float logprob_thold, float no_speech_thold,
                                                          float temperature_inc);
// Apply a named bundle of the four thresholds above: "conservative",
// "balanced" (== the shipped defaults, always a no-op) or "aggressive".
// "strict"/"default"/"loose" are accepted aliases. Mirrors the CLI's
// --sensitivity. Returns 0 on success, -1 on a null/empty argument, -2 for an
// unrecognised name — an unknown preset is REJECTED rather than silently
// treated as balanced, so a typo is visible. Call before transcribing; a later
// crispasr_session_set_fallback_thresholds() overrides it.
CRISPASR_API int crispasr_session_set_sensitivity(struct crispasr_session* s, const char* preset_name);
CRISPASR_API int crispasr_session_set_alt_n(struct crispasr_session* s, int n);
CRISPASR_API int crispasr_session_set_whisper_decode_extras(struct crispasr_session* s, int suppress_nst,
                                                            const char* suppress_regex, int carry_initial_prompt);
CRISPASR_API int crispasr_session_set_ask(struct crispasr_session* s, const char* prompt);

// TTS synthesis — returns malloc'd float32 PCM at 24 kHz mono.
// Caller frees with crispasr_pcm_free(). Returns nullptr on failure.
CRISPASR_API float* crispasr_session_synthesize(struct crispasr_session* s, const char* text, int* out_n_samples);
// UNMARKED synthesis (no watermark) — hard-refused (returns nullptr) unless the
// integrator first calls crispasr_session_accept_marking_responsibility(). Use
// crispasr_session_synthesize() for the default watermarked output.
CRISPASR_API float* crispasr_session_synthesize_raw(struct crispasr_session* s, const char* text, int* out_n_samples);
// Attest that the integrator accepts AI-content marking/disclosure responsibility
// (EU AI Act Art. 50). REQUIRED to use crispasr_session_synthesize_raw(); the
// default marked paths do not need it. `attestation` is recorded for audit.
CRISPASR_API int crispasr_session_accept_marking_responsibility(struct crispasr_session* s, const char* attestation);
// Declare whose voice the current PRESET voice is: "real_person" | "synthetic" |
// "unknown". Cloning is not the only way to produce a deep fake: a preset voice
// shipped inside a model can be an identifiable individual (a named donor, a
// corpus speaker such as VCTK's p225), and Art. 3(60) attaches to the audio
// resembling that person, not to which pipeline made it. Setting real_person
// makes the Art. 50(4) reminder fire for a non-cloned voice. It does NOT require
// a consent attestation — whether the donor agreed to the model being trained is
// a licensing matter settled upstream that you cannot attest to.
// Returns 0, -1 on a bad session, -2 on an unrecognised value.
CRISPASR_API int crispasr_session_set_speaker_identity(struct crispasr_session* s, const char* identity);

// Spoken AI-disclosure for voice clones (EU AI Act Art. 50(4)). The watermark
// on synthesize() covers the machine-readable marking duty (Art. 50(2)), but a
// deepfake additionally needs a VISIBLE OR AUDIBLE label, which a watermark is
// not. The CLI and server prepend one automatically; the ABI cannot (neutral-
// voice synthesis is not portable once a clone voice is applied), so it hands
// you the pieces and logs a one-time [MARKING] warning instead of refusing.
//
// disclaimer_text() is a static English string — use it for a visible label.
// get_disclaimer_pcm() synthesizes it in the neutral voice, in the session's
// target (else source) language where a translation exists, and MUST be called
// BEFORE crispasr_session_set_voice() installs a clone; afterwards it returns
// nullptr, because a disclosure spoken in the cloned voice would make the
// output more deceptive rather than less. Caller frees with crispasr_pcm_free().
CRISPASR_API const char* crispasr_session_disclaimer_text(void);
CRISPASR_API float* crispasr_session_get_disclaimer_pcm(struct crispasr_session* s, int* out_n_samples);

CRISPASR_API void crispasr_pcm_free(float* pcm);

// Speech-to-Speech — audio in → audio out via a single model pass.
// Supported on backends with S2S capability (lfm2-audio, mini-omni2, sidon,
// voxcpm2-vae).
// Returns malloc'd float32 PCM; caller frees with crispasr_pcm_free().
// out_text (optional): if non-null, receives the intermediate transcript
// (malloc'd, caller frees with free()). Returns nullptr on failure or
// if the backend doesn't support S2S.
CRISPASR_API float* crispasr_session_speech_to_speech(struct crispasr_session* s, const float* in_samples,
                                                      int n_in_samples, char** out_text, int* out_n_samples);

// Set hotwords for contextual biasing. Comma-separated list of words or
// phrases. For CTC/TDT backends (parakeet), configures the Aho-Corasick
// trie with the given boost factor. For LLM backends, the hotwords are
// prepended to the ask prompt on the next transcribe call.
// Pass NULL or empty string to clear. Returns 0 on success.
CRISPASR_API int crispasr_session_set_hotwords(struct crispasr_session* s, const char* hotwords, float boost);

// Human-readable error from the last failed synthesize call. Empty string
// when the last call succeeded. Pointer owned by the session.
CRISPASR_API const char* crispasr_session_last_synth_error(struct crispasr_session* s);

// Sample rate the backend expects for input PCM. Use with
// crispasr_audio_load_at_rate to load audio at the model's native rate,
// avoiding a lossy down-then-up resample. Returns 16000 for Whisper-family
// backends and 0 on error.
CRISPASR_API int crispasr_session_input_sample_rate(struct crispasr_session* s);

// Tell the session what sample rate the next PCM input call's audio is at.
// Backends that normally resample (e.g. 16 kHz → 24 kHz) will skip the
// step when the rate already matches. Defaults to 16000 for back-compat.
CRISPASR_API int crispasr_session_set_pcm_sample_rate(struct crispasr_session* s, int rate);

// #332: Sample rate of the PCM produced by synthesize / synthesize_raw /
// synthesize_streaming / get_disclaimer_pcm / speech_to_speech for this
// session's backend (the "backend-native rate" those calls document).
// Returns 0 for a NULL session or a backend that produces no audio output
// (ASR-only). Mirrors the CLI adapters' tts_sample_rate().
CRISPASR_API int crispasr_session_output_sample_rate(struct crispasr_session* s);

// #332: channel counts for the session's audio input (transcribe / s2s /
// voice input) and audio output (synthesize / s2s). Both are 1 (mono) for
// every current backend — source separation is the stereo exception and has
// its own surface (crispasr_session_separate*). Getters rather than
// documented constants so a future multi-channel backend is additive.
// Return 0 on a NULL session; output_channels is also 0 when the backend
// produces no audio output.
CRISPASR_API int crispasr_session_input_channels(struct crispasr_session* s);
CRISPASR_API int crispasr_session_output_channels(struct crispasr_session* s);

// CTC vocabulary access. Returns 0 / "" for backends without an exposed CTC
// vocabulary. The token text pointer is model-owned and must not be freed.
CRISPASR_API int crispasr_session_n_vocab(struct crispasr_session* s);
CRISPASR_API const char* crispasr_session_token_text(struct crispasr_session* s, int id);

// Per-frame dense CTC grid captured when crispasr_session_set_return_logits(s,1)
// was enabled before transcription. Frame-major:
// logits[t * n_logit_vocab + v]. Pointer is result-owned and valid until
// crispasr_session_result_free().
CRISPASR_API int crispasr_session_result_n_logit_frames(struct crispasr_session_result* r);
CRISPASR_API int crispasr_session_result_n_logit_vocab(struct crispasr_session_result* r);
CRISPASR_API const float* crispasr_session_result_logits(struct crispasr_session_result* r);

// Run the entire model: PCM -> log mel spectrogram -> encoder -> decoder -> text
// Not thread safe for same context
// Uses the specified decoding strategy to obtain the text.
CRISPASR_API int whisper_full(struct whisper_context* ctx, struct whisper_full_params params, const float* samples,
                              int n_samples);

CRISPASR_API int whisper_full_with_state(struct whisper_context* ctx, struct whisper_state* state,
                                         struct whisper_full_params params, const float* samples, int n_samples);

// Split the input audio in chunks and process each chunk separately using whisper_full_with_state()
// Result is stored in the default state of the context
// Not thread safe if executed in parallel on the same context.
// It seems this approach can offer some speedup in some cases.
// However, the transcription accuracy can be worse at the beginning and end of each chunk.
// For multiple processors, duration_ms bounds one interval before splitting;
// each worker decodes its slice without reapplying the global duration. Zero
// duration uses the remaining audio. With VAD, interval selection retains its
// existing processed-audio units. Negative offset/duration is invalid.
// Available token/DTW times receive the same chunk offset as segment times;
// negative unavailable-time sentinels and token alternatives are preserved.
// Worker errors are propagated after all started workers are joined. Failed
// parallel decoding discards partial results; callbacks already delivered by
// the first chunk cannot be retracted. Invalid inputs and null worker-state
// allocations return -1.
CRISPASR_API int whisper_full_parallel(struct whisper_context* ctx, struct whisper_full_params params,
                                       const float* samples, int n_samples, int n_processors);

// Number of generated text segments
// A segment can be a few words, a sentence, or even a paragraph.
CRISPASR_API int whisper_full_n_segments(struct whisper_context* ctx);
CRISPASR_API int whisper_full_n_segments_from_state(struct whisper_state* state);

// Language id associated with the context's default state
CRISPASR_API int whisper_full_lang_id(struct whisper_context* ctx);

// Language id associated with the provided state
CRISPASR_API int whisper_full_lang_id_from_state(struct whisper_state* state);

// Get the start and end time of the specified segment
CRISPASR_API int64_t whisper_full_get_segment_t0(struct whisper_context* ctx, int i_segment);
CRISPASR_API int64_t whisper_full_get_segment_t0_from_state(struct whisper_state* state, int i_segment);

CRISPASR_API int64_t whisper_full_get_segment_t1(struct whisper_context* ctx, int i_segment);
CRISPASR_API int64_t whisper_full_get_segment_t1_from_state(struct whisper_state* state, int i_segment);

// Get whether the next segment is predicted as a speaker turn
CRISPASR_API bool whisper_full_get_segment_speaker_turn_next(struct whisper_context* ctx, int i_segment);
CRISPASR_API bool whisper_full_get_segment_speaker_turn_next_from_state(struct whisper_state* state, int i_segment);

// Get the text of the specified segment
CRISPASR_API const char* whisper_full_get_segment_text(struct whisper_context* ctx, int i_segment);
CRISPASR_API const char* whisper_full_get_segment_text_from_state(struct whisper_state* state, int i_segment);

// Get number of tokens in the specified segment
CRISPASR_API int whisper_full_n_tokens(struct whisper_context* ctx, int i_segment);
CRISPASR_API int whisper_full_n_tokens_from_state(struct whisper_state* state, int i_segment);

// Get the token text of the specified token in the specified segment
CRISPASR_API const char* whisper_full_get_token_text(struct whisper_context* ctx, int i_segment, int i_token);
CRISPASR_API const char* whisper_full_get_token_text_from_state(struct whisper_context* ctx,
                                                                struct whisper_state* state, int i_segment,
                                                                int i_token);

CRISPASR_API whisper_token whisper_full_get_token_id(struct whisper_context* ctx, int i_segment, int i_token);
CRISPASR_API whisper_token whisper_full_get_token_id_from_state(struct whisper_state* state, int i_segment,
                                                                int i_token);

// Get token data for the specified token in the specified segment
// This contains probabilities, timestamps, etc. Times are in centiseconds.
// With VAD, available t0/t1/t_dtw values are mapped to the original audio
// timeline, like segment getters. Negative unavailable values are preserved.
// Mapping applies only to the returned copy; repeated reads do not alter state.
CRISPASR_API whisper_token_data whisper_full_get_token_data(struct whisper_context* ctx, int i_segment, int i_token);
CRISPASR_API whisper_token_data whisper_full_get_token_data_from_state(struct whisper_state* state, int i_segment,
                                                                       int i_token);

// Get the probability of the specified token in the specified segment
CRISPASR_API float whisper_full_get_token_p(struct whisper_context* ctx, int i_segment, int i_token);
CRISPASR_API float whisper_full_get_token_p_from_state(struct whisper_state* state, int i_segment, int i_token);

// Top-N alternative candidates for a sampled token. Returns 0 / 0 / 0.0f
// when alts are not captured (wparams.alt_n == 0, beam search, or i_alt
// out of range). The chosen token is not present in the alts list.
CRISPASR_API int whisper_full_get_token_n_alts(struct whisper_context* ctx, int i_segment, int i_token);
CRISPASR_API int whisper_full_get_token_n_alts_from_state(struct whisper_state* state, int i_segment, int i_token);
CRISPASR_API whisper_token whisper_full_get_token_alt_id(struct whisper_context* ctx, int i_segment, int i_token,
                                                         int i_alt);
CRISPASR_API whisper_token whisper_full_get_token_alt_id_from_state(struct whisper_state* state, int i_segment,
                                                                    int i_token, int i_alt);
CRISPASR_API float whisper_full_get_token_alt_p(struct whisper_context* ctx, int i_segment, int i_token, int i_alt);
CRISPASR_API float whisper_full_get_token_alt_p_from_state(struct whisper_state* state, int i_segment, int i_token,
                                                           int i_alt);

//
// Voice Activity Detection (VAD)
//

struct whisper_vad_context;

CRISPASR_API struct whisper_vad_params whisper_vad_default_params(void);

struct whisper_vad_context_params {
    int n_threads; // The number of threads to use for processing.
    bool use_gpu;
    int gpu_device; // CUDA device
};

CRISPASR_API struct whisper_vad_context_params whisper_vad_default_context_params(void);

CRISPASR_API struct whisper_vad_context* whisper_vad_init_from_file_with_params(
    const char* path_model, struct whisper_vad_context_params params);
CRISPASR_API struct whisper_vad_context* whisper_vad_init_with_params(struct whisper_model_loader* loader,
                                                                      struct whisper_vad_context_params params);

CRISPASR_API bool whisper_vad_detect_speech(struct whisper_vad_context* vctx, const float* samples, int n_samples);
// Like whisper_vad_detect_speech, but keeps the recurrent state and the
// waveform context from the previous call, so a stream can be scored one
// chunk at a time. The probabilities cover only the samples of THIS call.
CRISPASR_API bool whisper_vad_detect_speech_continue(struct whisper_vad_context* vctx, const float* samples,
                                                     int n_samples);
// Replaces the context's per-frame probabilities, for
// whisper_vad_segments_from_probs over probabilities kept by the caller.
CRISPASR_API void whisper_vad_set_probs(struct whisper_vad_context* vctx, const float* probs, int n_probs);

CRISPASR_API int whisper_vad_n_probs(struct whisper_vad_context* vctx);
CRISPASR_API float* whisper_vad_probs(struct whisper_vad_context* vctx);

struct whisper_vad_segments;

CRISPASR_API struct whisper_vad_segments* whisper_vad_segments_from_probs(struct whisper_vad_context* vctx,
                                                                          struct whisper_vad_params params);

CRISPASR_API struct whisper_vad_segments* whisper_vad_segments_from_samples(struct whisper_vad_context* vctx,
                                                                            struct whisper_vad_params params,
                                                                            const float* samples, int n_samples);

CRISPASR_API int whisper_vad_segments_n_segments(struct whisper_vad_segments* segments);

CRISPASR_API float whisper_vad_segments_get_segment_t0(struct whisper_vad_segments* segments, int i_segment);
CRISPASR_API float whisper_vad_segments_get_segment_t1(struct whisper_vad_segments* segments, int i_segment);

CRISPASR_API void whisper_vad_free_segments(struct whisper_vad_segments* segments);
CRISPASR_API void whisper_vad_free(struct whisper_vad_context* ctx);

// CrispASR C-ABI VAD helpers.
//
// crispasr_vad_segments is the legacy whisper_vad path (Silero or Euphon VAD-R) and returns
// malloc-owned [start_cs, end_cs] float pairs in centiseconds.
CRISPASR_API int crispasr_vad_segments(const char* vad_model_path, const float* pcm, int n_samples, int sample_rate,
                                       float threshold, int min_speech_ms, int min_silence_ms, int n_threads,
                                       bool use_gpu, float** out_spans);

// crispasr_vad_slices routes through CrispASR's shared VAD dispatcher and
// can use Silero, FireRedVAD, MarbleNet, Euphon VAD-R, or Whisper-VAD-EncDec depending
// on the concrete model path. "silero.bin+euphon.gguf" averages those two, here and
// wherever whisper_vad_* takes a model. It returns malloc-owned [start_s, end_s]
// float pairs in seconds. Passing threshold <= 0 leaves per-model default
// threshold behavior intact, including Whisper-VAD-EncDec auto-tuning.
CRISPASR_API int crispasr_vad_slices(const char* vad_model_path, const float* pcm, int n_samples, int sample_rate,
                                     float threshold, int min_speech_ms, int min_silence_ms, int speech_pad_ms,
                                     float max_chunk_duration_s, int n_threads, float** out_spans);

CRISPASR_API void crispasr_vad_free(float* spans);

// ─── Turn-taking for voice agents ──────────────────────────────────────
//
// crispasr_turns_* tells a voice agent when the user has finished their turn,
// interrupts it, or only responds shortly ("mm-hm"), from the user's audio and
// what the agent is playing. Needs an Euphon VAD-R model
// (huggingface.co/tetiai/euphon-vad-r-GGUF). All audio is 16 kHz mono.
//
//   crispasr_turns* t = crispasr_turns_open("euphon-vad-r-q8_0.gguf", 1);
//   for (each chunk) {
//       crispasr_turns_push(t, user, agent, n);
//       while (crispasr_turns_next(t, &event) == 1) ...
//   }
//
// Handles are independent of each other; use one from one thread at a time.
enum crispasr_turn_event_type {
    CRISPASR_TURN_SPEECH_START = 1,
    CRISPASR_TURN_SPEECH_END = 2,
    CRISPASR_TURN_END_OF_TURN = 3,      // the agent should answer
    CRISPASR_TURN_BARGE_IN = 4,         // the user interrupts: the agent should stop
    CRISPASR_TURN_USER_BACKCHANNEL = 5, // a short response while the agent speaks: go on
    CRISPASR_TURN_BACKCHANNEL = 6,      // a short reaction of the agent would fit now
    CRISPASR_TURN_FILLER = 7,           // the turn ended a while ago, the agent is still silent
    CRISPASR_TURN_USER_LAUGH = 8,
    CRISPASR_TURN_RAISED_VOICE = 9,
    CRISPASR_TURN_WHISPER = 10,
    CRISPASR_TURN_FILLED_PAUSE = 11,
};

struct crispasr_turn_event {
    int32_t type;       // crispasr_turn_event_type
    int32_t by_timeout; // END_OF_TURN: 1 if only the length of the silence decided it
    double time_s;      // stream time of the decision
    double at_s;        // when it began: the speech (SPEECH_START, BARGE_IN, USER_BACKCHANNEL),
                        // the silence (SPEECH_END, END_OF_TURN) or the sound; else time_s
    float probability;  // of the output that decided it; 0 for FILLER
};

struct crispasr_turn_probs {
    float vad, eot, backchannel, barge_in, user_laugh, raised_voice, whisper, filled_pause;
};

// NULL if the model cannot be loaded.
CRISPASR_API struct crispasr_turns* crispasr_turns_open(const char* model_path, int n_threads);
CRISPASR_API void crispasr_turns_free(struct crispasr_turns* t);
// Back to the start of a new conversation. Options stay.
CRISPASR_API void crispasr_turns_reset(struct crispasr_turns* t);
// Options: vad_on, vad_off, vad_min_on_ms, vad_min_off_ms, eot_threshold,
// eot_min_silence_ms, eot_max_silence_ms, barge_threshold, barge_min_ms,
// bc_threshold, bc_min_gap_s, bc_after_s, bc_max_eot, bc_in_pauses,
// filler_after_ms, para_threshold, para_min_ms. The defaults come from the model
// file and its authors. Returns 0, or -1 if there is no such option.
CRISPASR_API int crispasr_turns_set_option(struct crispasr_turns* t, const char* name, double value);
// Any number of samples; `agent` has as many as `user`, or is NULL while the agent
// is silent. Returns the number of events that wait for crispasr_turns_next, -1 for
// bad arguments, or -2 if the computation failed.
CRISPASR_API int crispasr_turns_push(struct crispasr_turns* t, const float* user, const float* agent, int n_samples);
// Takes the oldest event: 1, or 0 if there is none (-1 for bad arguments).
CRISPASR_API int crispasr_turns_next(struct crispasr_turns* t, struct crispasr_turn_event* out);
// Probabilities of the last complete 20 ms frame.
CRISPASR_API int crispasr_turns_get_probs(const struct crispasr_turns* t, struct crispasr_turn_probs* out);
// Whether the agent is speaking, if the application knows it: 1 or 0. -1 (the
// default) decides by the level of the agent's audio.
CRISPASR_API void crispasr_turns_set_agent_speaking(struct crispasr_turns* t, int speaking);
// 1 while it is the user's turn: from SPEECH_START with the agent silent, from
// BARGE_IN, or from when the agent stops while the user speaks, to END_OF_TURN.
CRISPASR_API int crispasr_turns_turn_open(const struct crispasr_turns* t);
// The application ended the user's turn itself; no END_OF_TURN follows for it.
CRISPASR_API void crispasr_turns_close_turn(struct crispasr_turns* t);

// ─── Chunk-boundary LCS dedup ──────────────────────────────────────────
//
// Sub-word LCS over emitted token ids — the algorithm upstream NeMo
// uses in `BatchedFrameASRTDT` for hypothesis stitching between
// overlap-save chunks. Bindings that drive `libcrispasr` chunk-by-chunk
// can call this between adjacent chunks to remove duplicate leading
// tokens that arise when chunk[i-1]'s right-extension and chunk[i]'s
// left-extension transcribe the same audio twice.
//
// Inputs are flat int32 arrays of token ids:
//   prev_tail_tokens : the LAST `n_prev` tokens emitted by chunk i-1
//     (you typically pick this as `delay_seconds * tokens_per_second`
//     so the search is bounded; for parakeet at 80 ms / 1 token-per-
//     frame, `delay_seconds * 12.5` is a safe upper bound).
//   curr_tokens      : the full token-id list emitted by chunk i.
//   min_lcs_length   : LCS lengths below this are ignored (no slice).
//                      Pass 1 to match NeMo's default; raise to 3-4
//                      if your audio has long-silence regions where
//                      blank tokens dominate the boundary.
//
// Returns the number of leading tokens of `curr_tokens` to drop. The
// caller is responsible for applying the slice to its own segment /
// word / text representation.
//
// Returns 0 on invalid input (null pointers, n_* <= 0) or when no LCS
// ≥ min_lcs_length is found.
CRISPASR_API int crispasr_lcs_dedup_prefix_count(const int32_t* prev_tail_tokens, int n_prev,
                                                 const int32_t* curr_tokens, int n_curr, int min_lcs_length);

// ─── AI-generated audio watermark ─────────────────────────────────────
//
// crispasr_session_synthesize() auto-embeds the watermark. Use
// crispasr_session_synthesize_raw() + crispasr_watermark_embed() only
// when you need DSP (speed change, mixing) between synthesis and
// watermarking. Two watermark modes:
//
// 1. **Built-in spread-spectrum** (default): frequency-domain pattern,
//    survives re-encoding and moderate compression.
// 2. **AudioSeal neural** (optional): Meta's SEANet-based watermark,
//    stronger robustness. Load via crispasr_watermark_load_model().
//
// When an AudioSeal model is loaded, embed/detect dispatch to it
// automatically. Otherwise they use the spread-spectrum fallback.
//
// crispasr_watermark_detect() returns confidence in [0, 1]:
//   > 0.65 — watermark present (AI-generated)
//   < 0.40 — no watermark detected
//
// Input: float32 mono PCM. AudioSeal expects 16 kHz; spread-spectrum
// works at any sample rate.
CRISPASR_API float crispasr_watermark_detect(const float* pcm, int n_samples);

// Embed watermark into float32 mono PCM (in-place).
//
// `alpha` controls spread-spectrum strength; ignored when AudioSeal is loaded.
// PASS alpha <= 0 — that selects the band-limited default (~0.05) which is
// what makes the mark reliably DETECTABLE, the property EU AI Act Art. 50(2)
// actually requires. An explicit positive alpha is used verbatim, so passing
// the old 0.005 documented here produces a mark too faint to find again on
// real speech: marking that cannot be detected is not marking. Only pass a
// literal alpha if you are deliberately A/B-ing watermark strength.
CRISPASR_API void crispasr_watermark_embed(float* pcm, int n_samples, float alpha);

// C2PA (Content Credentials) signing of an in-memory audio CONTAINER (WAV/MP3
// bytes, not raw PCM). Signs with the user cert/key (PEM file paths) when both
// are non-NULL, else a bundled self-signed default cert (works with no
// filesystem, including the browser). `format` is a C2PA MIME string, e.g.
// "audio/wav" or "audio/mpeg". Returns malloc'd signed bytes (free with
// crispasr_c2pa_free) and sets *out_len, or NULL when C2PA is unavailable, the
// container can't embed a manifest (AAC/Opus), or signing fails. Available to
// wasm / bindings / server, not just the CLI.
CRISPASR_API unsigned char* crispasr_c2pa_sign(const unsigned char* data, size_t len, const char* format,
                                               const char* cert_path, const char* key_path, size_t* out_len);
CRISPASR_API void crispasr_c2pa_free(unsigned char* p);

// Wrap float32 mono PCM into a 16-bit WAV carrying the AI-generated provenance
// metadata tag (standard WAV LIST/INFO chunk — interoperable, any tool reads it).
// The zero-cost provenance floor for wasm/bindings that only get raw PCM from
// synthesis. Returns malloc'd WAV bytes (free with crispasr_c2pa_free), *out_len
// set, or NULL on bad input. Feed to crispasr_c2pa_sign() to also embed a C2PA
// manifest.
CRISPASR_API unsigned char* crispasr_pcm_to_wav(const float* pcm, int n_samples, int sample_rate, size_t* out_len);

// Load an AudioSeal GGUF model for neural watermarking. Call once at
// startup. Returns 0 on success, -1 on failure (falls back to
// spread-spectrum). The model is shared across all subsequent
// embed/detect calls.
CRISPASR_API int crispasr_watermark_load_model(const char* gguf_path);

// ─── Atomic progress polling (Dart FFI) ──────────────────────────────
//
// Dart cannot use C function pointers as callbacks; instead it polls
// the module-level atomic via crispasr_get_progress(). Returns 0-100
// during transcription, -1 when idle.
CRISPASR_API int crispasr_get_progress(void);
CRISPASR_API void crispasr_reset_progress(void);

// ─── Audio decode ────────────────────────────────────────────────────
//
// Decode any supported audio file (WAV/MP3/FLAC/OGG/Opus/AAC/M4A/WebM/AMR/…)
// to 16 kHz mono float PCM. Returns 0 with a malloc-owned buffer in *out_pcm
// (free with crispasr_audio_free), *out_samples element count and
// *out_sample_rate (always 16000), or a negative error. No ffmpeg needed for
// the common formats (glint AAC/Opus, miniaudio, AudioToolbox/fdk, libopus, …).
CRISPASR_API int crispasr_audio_load(const char* path, float** out_pcm, int* out_samples, int* out_sample_rate);

// Like crispasr_audio_load but resamples to `target_rate` instead of 16 kHz.
// When the source audio already matches `target_rate`, no resampling occurs —
// avoids the quality-degrading down-then-up path for non-16 kHz backends.
CRISPASR_API int crispasr_audio_load_at_rate(const char* path, int target_rate, float** out_pcm, int* out_samples,
                                             int* out_sample_rate);

// Resample mono float PCM in memory with the CLI's Kaiser polyphase
// filter. Rates must be positive and <= 384000 Hz; maximum expansion is 64x.
// Returns 0, -1 for invalid input/size, or -2 for allocation failure. Success
// returns ceil(n_samples * target_rate / source_rate) samples, malloc-owned
// (free with crispasr_audio_free). Empty input succeeds with NULL/0. Errors
// reset non-NULL output arguments to NULL/0. Input is never modified.
CRISPASR_API int crispasr_audio_resample(const float* pcm, int n_samples, int source_rate, int target_rate,
                                         float** out_pcm, int* out_samples);

CRISPASR_API void crispasr_audio_free(float* pcm);

// ─── Stereo audio decode ─────────────────────────────────────────────
//
// Like crispasr_audio_load but returns stereo (2-channel) PCM.
// If the source is mono, both left and right receive the same data
// and *out_channels is 1. Always resamples to 16 kHz.
CRISPASR_API int crispasr_audio_load_stereo(const char* path, float** out_left, float** out_right, int* out_samples,
                                            int* out_sample_rate, int* out_channels);

// ─── Parallel transcription ─────────────────────────────────────────
//
// Thin wrapper around whisper_full_parallel with g_progress tracking.
CRISPASR_API int crispasr_transcribe_parallel(struct whisper_context* ctx, struct whisper_full_params params,
                                              const float* samples, int n_samples, int n_processors);

// Pointer form for bindings that cannot safely pass whisper_full_params by value.
// Uses the same progress-tracking path; rejects null params/context and bad counts.
CRISPASR_API int crispasr_transcribe_parallel_by_ref(struct whisper_context* ctx,
                                                     const struct whisper_full_params* params, const float* samples,
                                                     int n_samples, int n_processors);

// ─── DTW timestamp helpers ──────────────────────────────────────────
//
// crispasr_ctx_params_set_dtw: configure DTW token-level timestamps
// on a whisper_context_params before context init.
// Enabling DTW disables incompatible flash attention. Disabling DTW leaves
// the current flash-attention setting unchanged.
// crispasr_token_dtw_t: retrieve the DTW timestamp for a given token.
CRISPASR_API void crispasr_ctx_params_set_dtw(struct whisper_context_params* p, bool enable, int aheads_preset,
                                              int n_top);
CRISPASR_API int64_t crispasr_token_dtw_t(struct whisper_context* ctx, int i_segment, int i_token);

////////////////////////////////////////////////////////////////////////////

// Temporary helpers needed for exposing ggml interface

CRISPASR_API int whisper_bench_memcpy(int n_threads);
CRISPASR_API const char* whisper_bench_memcpy_str(int n_threads);
CRISPASR_API int whisper_bench_ggml_mul_mat(int n_threads);
CRISPASR_API const char* whisper_bench_ggml_mul_mat_str(int n_threads);

// Control logging output; default behavior is to print to stderr

CRISPASR_API void whisper_log_set(ggml_log_callback log_callback, void* user_data);

// Get the no_speech probability for the specified segment
CRISPASR_API float whisper_full_get_segment_no_speech_prob(struct whisper_context* ctx, int i_segment);
CRISPASR_API float whisper_full_get_segment_no_speech_prob_from_state(struct whisper_state* state, int i_segment);
#ifdef __cplusplus
}
#endif

#endif
