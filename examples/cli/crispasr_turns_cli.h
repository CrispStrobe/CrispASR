// crispasr_turns_cli.h — CLI dispatcher for `--turns`: when should a voice
// agent answer, and when should it stop? (#764)

#pragma once

struct whisper_params;

// Print the turn-taking events of every file in `params.fname_inp`: the left
// channel is the user, the right one the agent. A mono file is the user alone.
// Returns a process exit code.
int crispasr_run_turns(const whisper_params& params);
