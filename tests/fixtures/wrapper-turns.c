// crispasr_turns_* with fixed answers, for the wrapper contract tests.
// Every push gives BARGE_IN and then END_OF_TURN, which say what arrived.
#include "crispasr.h"
#include <stdlib.h>
#include <string.h>

struct crispasr_turns {
    struct crispasr_turn_event events[2];
    int waiting, open, agent_speaking;
    double threshold;
};
static int live, resets;
int probe_turns_live(void) {
    return live;
}
int probe_turns_resets(void) {
    return resets;
}

struct crispasr_turns* crispasr_turns_open(const char* model_path, int n_threads) {
    if (!model_path || strcmp(model_path, "t\xc3\xbcrn") || n_threads != 3) // UTF-8
        return NULL;
    struct crispasr_turns* t = calloc(1, sizeof(*t));
    t->agent_speaking = -1;
    live++;
    return t;
}
void crispasr_turns_free(struct crispasr_turns* t) {
    live -= t != NULL;
    free(t);
}
void crispasr_turns_reset(struct crispasr_turns* t) {
    t->waiting = t->open = 0;
    resets++;
}
int crispasr_turns_set_option(struct crispasr_turns* t, const char* name, double value) {
    if (strcmp(name, "eot_threshold"))
        return -1;
    t->threshold = value;
    return 0;
}
int crispasr_turns_push(struct crispasr_turns* t, const float* user, const float* agent, int n) {
    if (!t || n < 0 || (n > 0 && !user))
        return -1;
    if (n == 0)
        return 0;
    if (user[0] == 99.0f)
        return -2;
    const struct crispasr_turn_event a = {CRISPASR_TURN_BARGE_IN, 0, n, user[n - 1], agent ? agent[n - 1] : 0.0f};
    const struct crispasr_turn_event b = {CRISPASR_TURN_END_OF_TURN, 1, 1e6 + 0.125, 0.02, 0.5f};
    t->events[0] = b;
    t->events[1] = a;
    t->open = 1;
    return t->waiting = 2;
}
int crispasr_turns_next(struct crispasr_turns* t, struct crispasr_turn_event* out) {
    if (!t || !out)
        return -1;
    if (!t->waiting)
        return 0;
    *out = t->events[--t->waiting];
    return 1;
}
int crispasr_turns_get_probs(const struct crispasr_turns* t, struct crispasr_turn_probs* out) {
    const struct crispasr_turn_probs p = {(float)t->agent_speaking, (float)t->threshold, 3, 4, 5, 6, 7, 8};
    if (!t || !out)
        return -1;
    *out = p;
    return 0;
}
void crispasr_turns_set_agent_speaking(struct crispasr_turns* t, int speaking) {
    t->agent_speaking = speaking;
}
int crispasr_turns_turn_open(const struct crispasr_turns* t) {
    return t && t->open;
}
void crispasr_turns_close_turn(struct crispasr_turns* t) {
    t->open = 0;
}
