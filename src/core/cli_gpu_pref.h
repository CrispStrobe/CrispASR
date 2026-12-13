#pragma once
#include "crispasr.h"

// The CLI and libcrispasr can have separate copies of the inline preference
// storage. Set the library's copy at startup too. A negative index means auto.
extern "C" CRISPASR_API void crispasr_apply_cli_gpu_pref(const char* backend, int device);
