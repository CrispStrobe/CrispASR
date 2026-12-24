// SPDX-License-Identifier: MIT
#pragma once

// Test-only, synchronous and single-utterance. Calls for a given handle
// must be serialized. A non-null result is borrowed until the next call.
extern "C" {
void* granite5_open(const char* path, int threads);
const char* granite5_transcribe(void* handle, const float* pcm, int count);
const char* granite5_inspect(void* handle, const float* pcm, int count, const char* dump);
int granite5_repacked(void* handle);
void granite5_close(void* handle);
}
