// crispasr_turn_names.h — the names of crispasr_turn_event_type outside C:
// in /v1/realtime, in `crispasr --turns` and in Python.
#pragma once

inline const char* crispasr_turn_event_name(int type) {
    static const char* const names[] = {"speech_start",     "speech_end",  "end_of_turn", "barge_in",
                                        "user_backchannel", "backchannel", "filler",      "user_laugh",
                                        "raised_voice",     "whisper",     "filled_pause"};
    return type >= 1 && type <= 11 ? names[type - 1] : "unknown";
}
