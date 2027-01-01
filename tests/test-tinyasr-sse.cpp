#include "core/tinyasr_sse.h"

int main() {
    const auto first = core_tinyasr::stream_update("", "ask");
    if (first.text != "ask" || first.replace || !first.changed)
        return 1;
    const auto append = core_tinyasr::stream_update("ask", "ask not");
    if (append.text != " not" || append.replace || !append.changed)
        return 2;
    const auto revision = core_tinyasr::stream_update("ask us", "ask not");
    if (revision.text != "ask not" || !revision.replace || !revision.changed)
        return 3;
    const auto clear = core_tinyasr::stream_update("ask us", "");
    if (!clear.text.empty() || !clear.replace || !clear.changed)
        return 4;
    const auto finish = core_tinyasr::stream_update("ask not", "ask not");
    if (finish.changed)
        return 5;
    return 0;
}
