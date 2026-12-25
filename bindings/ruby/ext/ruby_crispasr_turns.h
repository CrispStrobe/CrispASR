/* CrispASR::TurnDetector: turn-taking for voice agents (crispasr_turns_*).
 * The declarations are those of include/crispasr.h, which this extension's
 * session code does not include. */
struct crispasr_turns;
struct crispasr_turn_event {
    int32_t type, by_timeout;
    double time_s, at_s;
    float probability;
};
struct crispasr_turn_probs {
    float vad, eot, backchannel, barge_in, user_laugh, raised_voice, whisper, filled_pause;
};
extern struct crispasr_turns* crispasr_turns_open(const char* model_path, int n_threads);
extern void crispasr_turns_free(struct crispasr_turns* t);
extern void crispasr_turns_reset(struct crispasr_turns* t);
extern int crispasr_turns_set_option(struct crispasr_turns* t, const char* name, double value);
extern int crispasr_turns_push(struct crispasr_turns* t, const float* user, const float* agent, int n_samples);
extern int crispasr_turns_next(struct crispasr_turns* t, struct crispasr_turn_event* out);
extern int crispasr_turns_get_probs(const struct crispasr_turns* t, struct crispasr_turn_probs* out);
extern void crispasr_turns_set_agent_speaking(struct crispasr_turns* t, int speaking);
extern int crispasr_turns_turn_open(const struct crispasr_turns* t);
extern void crispasr_turns_close_turn(struct crispasr_turns* t);

static VALUE cTurnEvent;

static void turns_gc_free(void* p) {
    crispasr_turns_free(p);
}
static const rb_data_type_t turns_type = {
    "CrispASR::TurnDetector", {0, turns_gc_free, 0}, 0, 0, RUBY_TYPED_FREE_IMMEDIATELY};

static struct crispasr_turns* turns_handle(VALUE self) {
    struct crispasr_turns* t = rb_check_typeddata(self, &turns_type);
    if (!t)
        rb_raise(rb_eRuntimeError, "TurnDetector is closed");
    return t;
}
static VALUE turns_allocate(VALUE klass) {
    return TypedData_Wrap_Struct(klass, &turns_type, NULL);
}
static void turns_set_option(struct crispasr_turns* t, VALUE name, VALUE value) {
    VALUE s = rb_String(name); // a Symbol or a String
    const double v = NUM2DBL(value);
    if (crispasr_turns_set_option(t, StringValueCStr(s), v) != 0)
        rb_raise(rb_eArgError, "no such option: %" PRIsVALUE, s);
}
static int turns_each_option(VALUE name, VALUE value, VALUE self) {
    turns_set_option(turns_handle(self), name, value);
    return ST_CONTINUE;
}
/* TurnDetector.new(model_path, n_threads = 1, eot_threshold: 0.5, ...) */
static VALUE turns_initialize(int argc, VALUE* argv, VALUE self) {
    VALUE path, threads, options;
    rb_scan_args(argc, argv, "11:", &path, &threads, &options);
    const int n = NIL_P(threads) ? 1 : NUM2INT(threads);
    const char* p = StringValueCStr(path);
    if (DATA_PTR(self))
        rb_raise(rb_eRuntimeError, "already initialized");
    DATA_PTR(self) = crispasr_turns_open(p, n);
    if (!DATA_PTR(self))
        rb_raise(rb_eRuntimeError, "turn-taking model could not open: %" PRIsVALUE, path);
    if (!NIL_P(options))
        rb_hash_foreach(options, turns_each_option, self);
    return self;
}
static VALUE turns_option(VALUE self, VALUE name, VALUE value) {
    turns_set_option(turns_handle(self), name, value);
    return Qnil;
}
/* An Array of numbers, or a String of native 32-bit floats (Array#pack("f*")), as
 * such a String, so that nothing leaks when a conversion raises. */
static VALUE turns_pcm(VALUE audio) {
    if (RB_TYPE_P(audio, T_STRING)) {
        if (RSTRING_LEN(audio) % (long)sizeof(float))
            rb_raise(rb_eArgError, "a String of 32-bit floats is needed");
        return rb_str_new_frozen(audio);
    }
    audio = rb_convert_type(audio, T_ARRAY, "Array", "to_ary");
    VALUE out = rb_str_buf_new(0);
    for (long i = 0; i < RARRAY_LEN(audio); i++) {
        const float v = (float)NUM2DBL(rb_ary_entry(audio, i));
        rb_str_buf_cat(out, (const char*)&v, sizeof(v));
    }
    return out;
}
static VALUE turns_push(int argc, VALUE* argv, VALUE self) {
    static const char* const names[] = {"speech_start",     "speech_end",  "end_of_turn", "barge_in",
                                        "user_backchannel", "backchannel", "filler",      "user_laugh",
                                        "raised_voice",     "whisper",     "filled_pause"};
    VALUE user, agent;
    rb_scan_args(argc, argv, "11", &user, &agent);
    user = turns_pcm(user);
    if (!NIL_P(agent)) {
        agent = turns_pcm(agent);
        if (RSTRING_LEN(agent) != RSTRING_LEN(user))
            rb_raise(rb_eArgError, "user and agent need the same number of samples");
    }
    const long n = RSTRING_LEN(user) / (long)sizeof(float);
    if (n > INT_MAX)
        rb_raise(rb_eArgError, "too many samples in one call");
    struct crispasr_turns* t = turns_handle(self); // the conversions above may have closed it
    VALUE events = rb_ary_new();
    if (n == 0)
        return events;
    const int rc = crispasr_turns_push(t, (const float*)RSTRING_PTR(user),
                                       NIL_P(agent) ? NULL : (const float*)RSTRING_PTR(agent), (int)n);
    RB_GC_GUARD(user);
    RB_GC_GUARD(agent);
    if (rc < 0)
        rb_raise(rb_eRuntimeError, "crispasr_turns_push failed (rc=%d)", rc);
    struct crispasr_turn_event e;
    while (crispasr_turns_next(t, &e) == 1)
        rb_ary_push(events, rb_struct_new(cTurnEvent, ID2SYM(rb_intern(names[e.type - 1])), DBL2NUM(e.time_s),
                                          DBL2NUM(e.at_s), DBL2NUM(e.probability), e.by_timeout ? Qtrue : Qfalse));
    return events;
}
static VALUE turns_probabilities(VALUE self) {
    struct crispasr_turn_probs p;
    crispasr_turns_get_probs(turns_handle(self), &p);
    VALUE h = rb_hash_new();
#define TURNS_PROB(name) rb_hash_aset(h, ID2SYM(rb_intern(#name)), DBL2NUM(p.name))
    TURNS_PROB(vad);
    TURNS_PROB(eot);
    TURNS_PROB(backchannel);
    TURNS_PROB(barge_in);
    TURNS_PROB(user_laugh);
    TURNS_PROB(raised_voice);
    TURNS_PROB(whisper);
    TURNS_PROB(filled_pause);
#undef TURNS_PROB
    return h;
}
/* true, false, or nil to decide by the level of the agent's audio */
static VALUE turns_set_agent_speaking(VALUE self, VALUE speaking) {
    crispasr_turns_set_agent_speaking(turns_handle(self), NIL_P(speaking) ? -1 : RTEST(speaking) ? 1 : 0);
    return speaking;
}
static VALUE turns_turn_open(VALUE self) {
    return crispasr_turns_turn_open(turns_handle(self)) ? Qtrue : Qfalse;
}
static VALUE turns_close_turn(VALUE self) {
    crispasr_turns_close_turn(turns_handle(self));
    return Qnil;
}
static VALUE turns_reset(VALUE self) {
    crispasr_turns_reset(turns_handle(self));
    return Qnil;
}
static VALUE turns_close(VALUE self) {
    struct crispasr_turns* t = rb_check_typeddata(self, &turns_type);
    DATA_PTR(self) = NULL;
    crispasr_turns_free(t);
    return Qnil;
}
static void turns_register(VALUE module) {
    cTurnEvent = rb_struct_define_under(module, "TurnEvent", "type", "time", "at", "probability", "by_timeout", NULL);
    VALUE c = rb_define_class_under(module, "TurnDetector", rb_cObject);
    rb_define_alloc_func(c, turns_allocate);
    rb_define_method(c, "initialize", turns_initialize, -1);
    rb_define_method(c, "set_option", turns_option, 2);
    rb_define_method(c, "push", turns_push, -1);
    rb_define_method(c, "probabilities", turns_probabilities, 0);
    rb_define_method(c, "agent_speaking=", turns_set_agent_speaking, 1);
    rb_define_method(c, "turn_open?", turns_turn_open, 0);
    rb_define_method(c, "close_turn", turns_close_turn, 0);
    rb_define_method(c, "reset", turns_reset, 0);
    rb_define_method(c, "close", turns_close, 0);
}
