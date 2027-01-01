#pragma once

#include <string>

namespace nemotron_fa {

// Strict UTF-8, explicit-unit whitespace rejection, NFKC, curly apostrophe
// folding, L/N/M category filtering and source-specific boundary trimming.
// ICU's Unicode version is exposed so reference receipts can qualify it.
bool clean_unit_unicode(const std::string& original, std::string& cleaned, std::string& error);
std::string tokenizer_unicode_version();

} // namespace nemotron_fa
