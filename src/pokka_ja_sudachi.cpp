// pokka_ja_sudachi.cpp -- SudachiPy 0.7.0 (sudachi.rs) mode C tokenization, see pokka_ja_sudachi.h.
// Comments name the sudachi.rs function each piece follows (paths relative to sudachipy-0.7.0/sudachi/src).

#include "pokka_ja_sudachi.h"

#include "pokka_ja_sudachi_norm.h"
#include "core/crispasr_sha256.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <iterator>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pokka_ja {

namespace {

using u32str = std::u32string;

// ---- UTF-8 / UTF-16 ---------------------------------------------------------------------------------------

// Decodes valid UTF-8 (Rust str) into code points with their byte offsets.
void decode_utf8(const std::string& s, std::vector<char32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        char32_t cp;
        size_t n;
        if (c < 0x80) {
            cp = c;
            n = 1;
        } else if ((c >> 5) == 6) {
            cp = c & 0x1F;
            n = 2;
        } else if ((c >> 4) == 14) {
            cp = c & 0x0F;
            n = 3;
        } else {
            cp = c & 0x07;
            n = 4;
        }
        for (size_t k = 1; k < n && i + k < s.size(); k++)
            cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        cps.push_back(cp);
        offs.push_back(i);
        i += n;
    }
}

void append_utf8(std::string& out, char32_t c) {
    if (c < 0x80)
        out.push_back((char)c);
    else if (c < 0x800) {
        out.push_back((char)(0xC0 | (c >> 6)));
        out.push_back((char)(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
        out.push_back((char)(0xE0 | (c >> 12)));
        out.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (c & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (c >> 18)));
        out.push_back((char)(0x80 | ((c >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (c & 0x3F)));
    }
}

size_t utf8_len(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s)
        n += (c & 0xC0) != 0x80;
    return n;
}

// dic/read/utf16_string.rs string_from_utf16le
std::string utf16le_to_utf8(const uint8_t* p, size_t units) {
    std::string out;
    for (size_t i = 0; i < units; i++) {
        char32_t u = (char32_t)(p[2 * i] | (p[2 * i + 1] << 8));
        if (u >= 0xD800 && u <= 0xDBFF && i + 1 < units) {
            const char32_t lo = (char32_t)(p[2 * i + 2] | (p[2 * i + 3] << 8));
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                i++;
            } else
                throw std::runtime_error("sudachi: invalid UTF-16 in dictionary");
        } else if (u >= 0xD800 && u <= 0xDFFF)
            throw std::runtime_error("sudachi: invalid UTF-16 in dictionary");
        append_utf8(out, u);
    }
    return out;
}

// ---- dic/read -----------------------------------------------------------------------------------------------

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    void need(size_t n) const {
        if ((size_t)(end - p) < n)
            throw std::runtime_error("sudachi: truncated dictionary");
    }
    uint64_t le_u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 7; i >= 0; i--)
            v = (v << 8) | p[i];
        p += 8;
        return v;
    }
    int16_t le_i16() {
        need(2);
        const int16_t v = (int16_t)(uint16_t)(p[0] | (p[1] << 8));
        p += 2;
        return v;
    }
    uint64_t varint64() { // dic/read/varint.rs (LEB128, at most 10 bytes)
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            need(1);
            const uint64_t b = *p++;
            if (shift == 63) {
                if (b >= 0x02)
                    throw std::runtime_error("sudachi: invalid varint");
                return v | (b << 63);
            }
            if (b < 0x80)
                return v | (b << shift);
            v |= (b & 0x7f) << shift;
        }
        return v;
    }
    uint32_t varint32() {
        const uint64_t v = varint64();
        if (v & ~0xffffffffull)
            throw std::runtime_error("sudachi: invalid varint32");
        return (uint32_t)v;
    }
    std::string utf8_string() {
        const uint32_t n = varint32();
        need(n);
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
    std::string utf16_string() { // dic/read/utf16_string.rs utf16_string
        const int16_t n = le_i16();
        if (n <= 0)
            return std::string();
        need((size_t)n * 2);
        std::string s = utf16le_to_utf8(p, (size_t)n);
        p += (size_t)n * 2;
        return s;
    }
};

uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
int16_t rd_i16(const uint8_t* p) {
    return (int16_t)(uint16_t)(p[0] | (p[1] << 8));
}

// ---- dic/category_type.rs ---------------------------------------------------------------------------------

enum Cat : uint32_t {
    C_DEFAULT = 1u << 0,
    C_SPACE = 1u << 1,
    C_KANJI = 1u << 2,
    C_SYMBOL = 1u << 3,
    C_NUMERIC = 1u << 4,
    C_ALPHA = 1u << 5,
    C_HIRAGANA = 1u << 6,
    C_KATAKANA = 1u << 7,
    C_KANJINUMERIC = 1u << 8,
    C_GREEK = 1u << 9,
    C_CYRILLIC = 1u << 10,
    C_USER1 = 1u << 11,
    C_USER2 = 1u << 12,
    C_USER3 = 1u << 13,
    C_USER4 = 1u << 14,
    C_NOOOVBOW = 1u << 30,
    C_NOOOVEOW = 1u << 31,
};
constexpr uint32_t C_ALL_FLAGS = 0xFFFFFFFFu; // CategoryType::all(): every defined bit (ALL covers bits 0..29)

bool parse_cat(const std::string& s, uint32_t& out) { // impl FromStr for CategoryType
    static const std::map<std::string, uint32_t> m = {
        {"DEFAULT", C_DEFAULT},   {"SPACE", C_SPACE},       {"KANJI", C_KANJI},
        {"SYMBOL", C_SYMBOL},     {"NUMERIC", C_NUMERIC},   {"ALPHA", C_ALPHA},
        {"HIRAGANA", C_HIRAGANA}, {"KATAKANA", C_KATAKANA}, {"KANJINUMERIC", C_KANJINUMERIC},
        {"GREEK", C_GREEK},       {"CYRILLIC", C_CYRILLIC}, {"USER1", C_USER1},
        {"USER2", C_USER2},       {"USER3", C_USER3},       {"USER4", C_USER4},
        {"NOOOVBOW", C_NOOOVBOW}, {"NOOOVEOW", C_NOOOVEOW}, {"ALL", 0x3FFFFFFFu},
    };
    auto it = m.find(s);
    if (it == m.end())
        return false;
    out = it->second;
    return true;
}

bool rust_whitespace(char32_t c) { // char::is_whitespace (Unicode White_Space)
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::vector<std::string> split_ws(const std::string& line) { // str::split_whitespace
    std::vector<char32_t> cps;
    std::vector<size_t> offs;
    decode_utf8(line, cps, offs);
    std::vector<std::string> cols;
    size_t start = std::string::npos;
    for (size_t i = 0; i <= cps.size(); i++) {
        const bool ws = i == cps.size() || rust_whitespace(cps[i]);
        const size_t b = i < cps.size() ? offs[i] : line.size();
        if (ws && start != std::string::npos) {
            cols.push_back(line.substr(start, b - start));
            start = std::string::npos;
        } else if (!ws && start == std::string::npos)
            start = b;
    }
    return cols;
}

std::string trim(const std::string& s) { // str::trim
    std::vector<char32_t> cps;
    std::vector<size_t> offs;
    decode_utf8(s, cps, offs);
    size_t b = 0, e = cps.size();
    while (b < e && rust_whitespace(cps[b]))
        b++;
    while (e > b && rust_whitespace(cps[e - 1]))
        e--;
    if (b == e)
        return std::string();
    const size_t bb = offs[b], eb = e < cps.size() ? offs[e] : s.size();
    return s.substr(bb, eb - bb);
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary); // UTF-8 path, also on Windows
    if (!f)
        throw std::runtime_error("sudachi: cannot open " + path);
    std::vector<std::string> lines;
    std::string l;
    while (std::getline(f, l)) {
        if (!l.empty() && l.back() == '\r')
            l.pop_back();
        lines.push_back(l);
    }
    return lines;
}

// ---- dic/character_category.rs ----------------------------------------------------------------------------

struct CharacterCategory {
    std::vector<uint32_t> boundaries;
    std::vector<uint32_t> categories{C_DEFAULT};

    void load(const std::vector<std::string>& lines) { // read_character_definition + compile
        struct CatRange {
            uint32_t begin, end, cats;
        };
        std::vector<CatRange> ranges;
        for (const auto& raw : lines) {
            const std::string line = trim(raw);
            if (line.empty() || line[0] == '#' || line.compare(0, 2, "0x") != 0)
                continue;
            const auto cols = split_ws(line);
            if (cols.size() < 2)
                throw std::runtime_error("sudachi: char.def: invalid line '" + line + "'");
            const size_t dots = cols[0].find("..");
            auto hex = [](std::string h) {
                if (h.compare(0, 2, "0x") == 0)
                    h = h.substr(2);
                return (uint32_t)std::stoul(h, nullptr, 16);
            };
            const uint32_t begin = hex(cols[0].substr(0, dots));
            const uint32_t end = dots == std::string::npos ? begin + 1 : hex(cols[0].substr(dots + 2)) + 1;
            if (begin >= end)
                throw std::runtime_error("sudachi: char.def: invalid range '" + line + "'");
            uint32_t cats = 0;
            for (size_t k = 1; k < cols.size() && cols[k][0] != '#'; k++) {
                uint32_t t;
                if (!parse_cat(cols[k], t))
                    throw std::runtime_error("sudachi: char.def: invalid type " + cols[k]);
                cats |= t;
            }
            ranges.push_back({begin, end, cats});
        }
        if (ranges.empty()) {
            boundaries.clear();
            categories = {C_DEFAULT};
            return;
        }
        std::set<uint32_t> bset;
        for (const auto& r : ranges) {
            bset.insert(r.begin);
            bset.insert(r.end);
        }
        const std::vector<uint32_t> b(bset.begin(), bset.end());
        std::vector<uint32_t> cat(b.size(), 0);
        for (const auto& r : ranges) {
            const size_t start = (size_t)(std::lower_bound(b.begin(), b.end(), r.begin) - b.begin()) + 1;
            for (size_t i = start; i < b.size(); i++) {
                if (b[i] > r.end)
                    break;
                cat[i] |= r.cats;
            }
        }
        cat[0] = C_DEFAULT;
        std::vector<uint32_t> fb, fc;
        uint32_t last_cat = cat[0], last_b = b[0];
        for (size_t i = 1; i < cat.size(); i++) {
            if (cat[i] == last_cat) {
                last_b = b[i];
                continue;
            }
            fb.push_back(last_b);
            fc.push_back(last_cat);
            last_cat = cat[i];
            last_b = b[i];
        }
        fc.push_back(last_cat);
        fb.push_back(last_b);
        for (auto& c : fc)
            if (c == 0)
                c = C_DEFAULT;
        fc.push_back(C_DEFAULT);
        boundaries = fb;
        categories = fc;
    }

    uint32_t get(char32_t c) const { // get_category_types
        if (boundaries.empty())
            return C_DEFAULT;
        const auto it = std::lower_bound(boundaries.begin(), boundaries.end(), (uint32_t)c);
        const size_t idx = (size_t)(it - boundaries.begin());
        if (it != boundaries.end() && *it == (uint32_t)c)
            return categories[idx + 1];
        return categories[idx];
    }
};

// ---- the dictionary ---------------------------------------------------------------------------------------

constexpr uint32_t WORD_MASK = 0x0fffffffu;
constexpr uint32_t OOV_FLAG = 0xf0000000u; // WordId::oov(pos): dict 0xF

// The dictionary file, memory-mapped where possible (lookups touch a small part of its ~200 MB).
struct Bytes {
    const uint8_t* ptr = nullptr;
    size_t n = 0;
    std::vector<uint8_t> owned;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    const void* view = nullptr;
#else
    void* map = nullptr;
#endif
    ~Bytes() {
#ifdef _WIN32
        if (view)
            UnmapViewOfFile(view);
        if (mapping)
            CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE)
            CloseHandle(file);
#else
        if (map)
            munmap(map, n);
#endif
    }
    void load(const std::string& path) {
#ifdef _WIN32
        // UTF-8 path -> wide (the dictionary may sit under a user directory with non-ASCII characters)
        const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(wn > 0 ? (size_t)wn : 0, L'\0');
        if (wn > 0)
            MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);
        file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
        LARGE_INTEGER fsize;
        if (file != INVALID_HANDLE_VALUE && GetFileSizeEx(file, &fsize) && fsize.QuadPart > 0) {
            mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mapping)
                view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            if (view) {
                ptr = (const uint8_t*)view;
                n = (size_t)fsize.QuadPart;
                return;
            }
        }
        // fall back to reading the file below
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && st.st_size > 0) {
                void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                if (m != MAP_FAILED) {
                    map = m;
                    ptr = (const uint8_t*)m;
                    n = (size_t)st.st_size;
                }
            }
            ::close(fd);
            if (ptr)
                return;
        }
#endif
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary); // UTF-8 path, also on Windows
        if (!f)
            throw std::runtime_error("sudachi: cannot open " + path);
        f.seekg(0, std::ios::end);
        const std::streamoff sz = f.tellg();
        f.seekg(0);
        owned.resize((size_t)sz);
        if (!f.read((char*)owned.data(), sz))
            throw std::runtime_error("sudachi: cannot read " + path);
        ptr = owned.data();
        n = owned.size();
    }
    size_t size() const { return n; }
    const uint8_t* data() const { return ptr; }
};

struct Dict {
    Bytes bytes;
    const uint8_t* conn = nullptr;
    int num_left = 0, num_right = 0;
    std::vector<std::vector<std::string>> pos_list;
    const uint32_t* trie = nullptr;
    size_t trie_len = 0;
    const uint8_t* word_ptrs = nullptr;
    size_t word_ptrs_len = 0;
    const uint8_t* entries = nullptr;
    size_t entries_len = 0;
    const uint8_t* strings = nullptr;
    size_t strings_len = 0;

    void load(const std::string& path) { // dic/description.rs Description::load + binary_loader.rs
        bytes.load(path);
        Reader r{bytes.data(), bytes.data() + bytes.size()};
        {
            Reader v0 = r; // check_v0_format: the legacy header versions are rejected
            const uint64_t ver = v0.le_u64();
            for (uint64_t legacy : {0x7366d3f18bd111e7ull, 0xce9f011a92394434ull, 0xa50f31188bd211e7ull,
                                    0x9fdeb5a90168d868ull, 0xca9811756ff64fb0ull})
                if (ver == legacy)
                    throw std::runtime_error("sudachi: V0 dictionary format is not supported");
        }
        static const char magic[] = "SudachiBinaryDic";
        r.need(16);
        if (std::memcmp(r.p, magic, 16) != 0)
            throw std::runtime_error("sudachi: '" + path + "' is not a Sudachi dictionary");
        r.p += 16;
        if (r.le_u64() != 1)
            throw std::runtime_error("sudachi: unsupported dictionary version");
        r.le_u64();      // creation time
        r.le_u64();      // flags
        r.utf8_string(); // comment
        r.utf8_string(); // signature
        const std::string reference = r.utf8_string();
        if (!reference.empty())
            throw std::runtime_error("sudachi: '" + path + "' is not a system dictionary");
        r.varint32(); // num_indexed_entries
        r.varint32(); // num_total_entries
        const uint32_t n_blocks = r.varint32();
        std::map<std::string, std::pair<uint64_t, uint64_t>> blocks;
        for (uint32_t i = 0; i < n_blocks; i++) {
            const std::string name = r.utf8_string();
            const uint64_t start = r.varint64();
            const uint64_t size = r.varint64();
            blocks[name] = {start, size};
        }
        auto block = [&](const char* name, size_t& len) -> const uint8_t* {
            auto it = blocks.find(name);
            if (it == blocks.end())
                throw std::runtime_error(std::string("sudachi: dictionary part not found: ") + name);
            if (it->second.first + it->second.second > bytes.size())
                throw std::runtime_error(std::string("sudachi: dictionary part out of range: ") + name);
            len = (size_t)it->second.second;
            return bytes.data() + it->second.first;
        };
        size_t len;
        const uint8_t* cm = block("ConnMatrix", len); // dic/connect.rs
        num_left = rd_i16(cm);
        num_right = rd_i16(cm + 2);
        if (len < 4 + (size_t)num_left * num_right * 2)
            throw std::runtime_error("sudachi: connection matrix truncated");
        conn = cm + 4;
        const uint8_t* pos = block("POS", len); // dic/pos.rs
        Reader pr{pos, pos + len};
        const int16_t n_pos = pr.le_i16();
        for (int i = 0; i < n_pos; i++) {
            std::vector<std::string> p(6);
            for (auto& s : p)
                s = pr.utf16_string();
            pos_list.push_back(p);
        }
        const uint8_t* t = block("TrieIndex", len);
        trie = (const uint32_t*)t; // little-endian hosts only (checked in Sudachi::load)
        trie_len = len / 4;
        word_ptrs = block("WordPointers", word_ptrs_len);
        entries = block("Entries", entries_len);
        strings = block("Strings", strings_len);
    }

    int16_t conn_cost(uint16_t left, uint16_t right) const { // ConnectionMatrix::cost
        return rd_i16(conn + 2 * ((size_t)right * num_left + left));
    }

    void word_param(uint32_t entry, int16_t& l, int16_t& r, int16_t& c) const { // WordParams::get_params
        const uint8_t* p = entries + (size_t)entry * 8;
        l = rd_i16(p);
        r = rd_i16(p + 2);
        c = rd_i16(p + 4);
    }

    // dic/lexicon/strings.rs StringPointer::decode + CompactedStrings::get_string
    std::string get_string(uint32_t encoded) const {
        const uint32_t base_value = encoded >> 27;
        const uint32_t max_simple = 31 - 12; // MAX_SIMPLE_LENGTH
        const uint32_t add_bits = base_value > max_simple ? base_value - max_simple : 0;
        const uint32_t non_fixed = (encoded & 0x07ff0000u) >> (16 + 12 - add_bits);
        const uint32_t implicit_bit = (1u << 12) >> (13 - add_bits);
        const uint32_t length = (base_value - add_bits) + (non_fixed | implicit_bit);
        const uint32_t alignment = add_bits > 0 ? add_bits - 1 : 0;
        const uint32_t offset = (encoded & (0x07ffffffu >> alignment)) << alignment;
        if ((size_t)offset * 2 + (size_t)length * 2 > strings_len)
            throw std::runtime_error("sudachi: string pointer out of range");
        return utf16le_to_utf8(strings + (size_t)offset * 2, length);
    }

    // dic/word_info/binary.rs WordInfoFixedData::from_entry_bytes (the fields mode C surface / reading use)
    int16_t pos_id(uint32_t entry) const { return rd_i16(entries + (size_t)entry * 8 + 6); }
    std::string headword(uint32_t entry) const { return get_string(rd_u32(entries + (size_t)entry * 8 + 8)); }
    std::string reading(uint32_t entry) const { return get_string(rd_u32(entries + (size_t)entry * 8 + 12)); }
    std::string normalized_form(uint32_t entry) const { // strings_cache.rs normalized_form (system dictionary)
        const uint32_t ref = rd_u32(entries + (size_t)entry * 8 + 16);
        return headword(ref == entry ? entry : (ref & WORD_MASK));
    }

    // dic/lexicon/trie.rs (darts-clone double array) common_prefix_iterator + word_id_table.rs entries
    template <typename F> void lookup(const std::string& input, size_t offset, F emit) const {
        auto offset_of = [](uint32_t unit) { return (size_t)((unit >> 10) << ((unit & (1u << 9)) >> 6)); };
        size_t node_pos = offset_of(trie[0]);
        for (size_t i = offset; i < input.size(); i++) {
            const size_t k = (unsigned char)input[i];
            node_pos ^= k;
            if (node_pos >= trie_len)
                return;
            const uint32_t unit = trie[node_pos];
            if ((unit & ((1u << 31) | 0xFFu)) != k)
                return;
            node_pos ^= offset_of(unit);
            if ((unit >> 8) & 1) {
                const uint32_t value = trie[node_pos] & ((1u << 31) - 1);
                Reader wr{word_ptrs + value, word_ptrs + word_ptrs_len}; // DeltaCompressedEntryIdIter
                const uint32_t count = wr.varint32();
                uint32_t sum = 0;
                for (uint32_t c = 0; c < count; c++) {
                    sum += wr.varint32();
                    emit(sum, i + 1);
                }
            }
        }
    }

    int pos_index(const std::vector<std::string>& p) const { // Grammar::get_part_of_speech_id
        for (size_t i = 0; i < pos_list.size(); i++)
            if (pos_list[i] == p)
                return (int)i;
        return -1;
    }
};

// ---- analysis ---------------------------------------------------------------------------------------------

struct Node { // analysis/inner.rs Node
    uint16_t begin = 0, end = 0, left_id = 0, right_id = 0;
    int16_t cost = 0;
    uint32_t word_id = 0; // entry id, or OOV_FLAG | pos_id
    bool is_oov() const { return (word_id >> 28) == 0xF; }
};

struct VNode {
    int32_t total_cost;
    uint16_t right_id;
};

struct NodeIdx {
    uint16_t end = 0xFFFF, index = 0xFFFF;
};

struct Lattice { // analysis/lattice.rs
    std::vector<std::vector<VNode>> ends;
    std::vector<std::vector<Node>> ends_full;
    std::vector<std::vector<NodeIdx>> indices;
    NodeIdx eos;
    bool has_eos = false;
    size_t size = 0;

    void reset(size_t length) {
        ends.assign(length + 1, {});
        ends_full.assign(length + 1, {});
        indices.assign(length + 1, {});
        has_eos = false;
        size = length + 1;
        ends[0].push_back({0, 0}); // connect_bos
    }
    std::pair<NodeIdx, int32_t> connect_node(const Node& r, const Dict& d) const {
        int32_t min_cost = INT32_MAX;
        NodeIdx prev;
        const auto& lefts = ends[r.begin];
        for (size_t i = 0; i < lefts.size(); i++) {
            if (lefts[i].total_cost == INT32_MAX)
                continue;
            const int32_t c = lefts[i].total_cost + (int32_t)d.conn_cost(lefts[i].right_id, r.left_id) + r.cost;
            if (c < min_cost) {
                min_cost = c;
                prev = {r.begin, (uint16_t)i};
            }
        }
        return {prev, min_cost};
    }
    void insert(const Node& n, const Dict& d) {
        const auto pc = connect_node(n, d);
        ends[n.end].push_back({pc.second, n.right_id});
        indices[n.end].push_back(pc.first);
        ends_full[n.end].push_back(n);
    }
    void connect_eos(const Dict& d) {
        Node eosn;
        eosn.begin = eosn.end = (uint16_t)(size - 1);
        const auto pc = connect_node(eosn, d);
        if (pc.second == INT32_MAX)
            throw std::runtime_error("sudachi: EOS isn't connected to BOS");
        eos = pc.first;
        has_eos = true;
    }
    bool has_previous_node(size_t i) const { return i < ends.size() && !ends[i].empty(); }
    std::vector<NodeIdx> top_path() const { // fill_top_path (BOS-first after the reverse)
        std::vector<NodeIdx> r;
        if (!has_eos)
            return r;
        NodeIdx idx = eos;
        r.push_back(idx);
        for (;;) {
            const NodeIdx prev = indices[idx.end][idx.index];
            if (prev.end != 0) {
                r.push_back(prev);
                idx = prev;
            } else
                break;
        }
        std::reverse(r.begin(), r.end());
        return r;
    }
    const Node* minimum_node(size_t begin, size_t end, int32_t* total) const { // get_minimum_node
        if (end >= ends_full.size())
            return nullptr;
        const Node* best = nullptr;
        for (size_t i = 0; i < ends_full[end].size(); i++) {
            const Node& n = ends_full[end][i];
            if (n.begin != begin)
                continue;
            if (!best || n.cost < best->cost) {
                best = &n;
                *total = ends[end][i].total_cost;
            }
        }
        return best;
    }
};

struct ResultNode { // analysis/node.rs ResultNode + the WordInfo strings mode C reads
    Node inner;
    int32_t total_cost = 0;
    size_t begin_bytes = 0, end_bytes = 0;
    int pos_id = 0;
    std::string headword, reading, normalized;
};

// ---- input buffer (input_text/buffer.rs, buffer/edit.rs) -----------------------------------------------------

struct Edit {
    size_t begin, end;
    std::string with;
};

struct InputBuffer {
    std::string original, modified;
    std::vector<size_t> m2o;
    // after build()
    std::vector<char32_t> chars;
    std::vector<size_t> c2b, b2c;
    std::vector<bool> bow;
    std::vector<uint32_t> cat;
    std::vector<size_t> cat_continuity;

    void start(const std::string& text) {
        if (text.size() > 65535 / 4 * 3)
            throw std::runtime_error("sudachi: input is too long");
        original = text;
        modified = text;
        m2o.resize(text.size() + 1);
        for (size_t i = 0; i <= text.size(); i++)
            m2o[i] = i;
    }

    void commit(std::vector<Edit>& edits) { // InputBuffer::commit -> resolve_edits
        if (edits.empty())
            return;
        std::string target;
        std::vector<size_t> tm;
        size_t start = 0;
        long cur_len = (long)modified.size();
        for (const auto& e : edits) {
            target.append(modified, start, e.begin - start);
            tm.insert(tm.end(), m2o.begin() + (long)start, m2o.begin() + (long)e.begin);
            start = e.end;
            if (!e.with.empty()) { // add_replace
                target += e.with;
                tm.push_back(m2o[e.begin]);
                for (size_t k = 1; k < e.with.size(); k++)
                    tm.push_back(m2o[e.end]);
            }
            cur_len += (long)e.with.size() - (long)(e.end - e.begin);
            if (cur_len > 65535)
                throw std::runtime_error("sudachi: input is too long");
        }
        target.append(modified, start, std::string::npos);
        tm.insert(tm.end(), m2o.begin() + (long)start, m2o.end());
        if (!tm.empty())
            tm[0] = 0;
        modified.swap(target);
        m2o.swap(tm);
        edits.clear();
    }

    void build(const CharacterCategory& cc) { // InputBuffer::build
        std::vector<size_t> offs;
        decode_utf8(modified, chars, offs);
        cat.assign(chars.size(), 0);
        c2b.clear();
        b2c.clear();
        bow.assign(modified.size(), false);
        const uint32_t non_starting = C_ALPHA | C_GREEK | C_CYRILLIC;
        uint32_t prev_cat = 0;
        size_t last_offset = 0, last_chidx = 0;
        for (size_t ci = 0; ci < chars.size(); ci++) {
            const size_t bidx = offs[ci];
            const uint32_t c = cc.get(chars[ci]);
            cat[ci] = c;
            c2b.push_back(bidx);
            b2c.insert(b2c.end(), bidx - last_offset, last_chidx);
            last_offset = bidx;
            last_chidx = ci;
            bow[bidx] = (c & non_starting) ? !(c & prev_cat) : true;
            prev_cat = c;
        }
        b2c.insert(b2c.end(), modified.size() - last_offset, last_chidx);
        c2b.push_back(b2c.size());
        b2c.push_back(last_chidx + 1);
        // fill_cat_continuity
        cat_continuity.clear();
        size_t length = 1;
        for (size_t s = 0; s < cat.size(); s++) {
            if (length > 1) {
                length--;
                cat_continuity.push_back(length);
                continue;
            }
            uint32_t common = cat[s];
            length = 1;
            while (s + length < cat.size()) {
                common &= cat[s + length];
                if (!common)
                    break;
                length++;
            }
            cat_continuity.push_back(length);
        }
    }

    bool can_bow(size_t byte_off) const { return bow[byte_off]; }
    bool can_oov_bow(size_t ci) const { return !(cat[ci] & C_NOOOVBOW) && (ci == 0 || !(cat[ci - 1] & C_NOOOVEOW)); }
    uint32_t cat_of_range(size_t b, size_t e) const {
        if (b >= e)
            return 0;
        uint32_t r = C_ALL_FLAGS;
        for (size_t i = b; i < e; i++)
            r &= cat[i];
        return r;
    }
    size_t word_candidate_length(size_t ci) const {
        for (size_t i = ci + 1; i < chars.size(); i++)
            if (can_bow(c2b[i]))
                return i - ci;
        return chars.size() - ci;
    }
    std::string curr_slice_c(size_t b, size_t e) const { return modified.substr(c2b[b], c2b[e] - c2b[b]); }
    std::string orig_slice(size_t bb, size_t be) const { return original.substr(m2o[bb], m2o[be] - m2o[bb]); }
};

// ---- plugin/path_rewrite/join_numeric/numeric_parser{,/string_number}.rs ------------------------------------

struct StringNumber {
    std::string significand;
    size_t scale = 0;
    int point = -1;
    bool is_all_zero = true;

    void clear() {
        significand.clear();
        scale = 0;
        point = -1;
        is_all_zero = true;
    }
    void append(int i) {
        if (i != 0)
            is_all_zero = false;
        significand += std::to_string(i);
    }
    void shift_scale(int i) {
        if (is_zero())
            significand += "1";
        scale = (size_t)((int)scale + i);
    }
    bool add(StringNumber& n) {
        if (n.is_zero())
            return true;
        if (is_zero()) {
            significand += n.significand;
            scale = n.scale;
            point = n.point;
            return true;
        }
        normalize_scale();
        const size_t length = n.int_length();
        if (scale >= length) {
            fill_zero(scale - length);
            if (n.point >= 0)
                point = (int)significand.size() + n.point;
            significand += n.significand;
            scale = n.scale;
            return true;
        }
        return false;
    }
    bool set_point() {
        if (scale == 0 && point < 0) {
            point = (int)significand.size();
            return true;
        }
        return false;
    }
    size_t int_length() {
        normalize_scale();
        if (point >= 0)
            return (size_t)point;
        return significand.size() + scale;
    }
    bool is_zero() const { return significand.empty(); }
    std::string get_normalized() {
        if (is_zero())
            return "0";
        normalize_scale();
        if (scale > 0)
            fill_zero(scale);
        else if (point >= 0) {
            significand.insert((size_t)point, 1, '.');
            if (point == 0)
                significand.insert(0, 1, '0');
            size_t n_last_zero = 0;
            while (n_last_zero < significand.size() && significand[significand.size() - 1 - n_last_zero] == '0')
                n_last_zero++;
            significand.resize(significand.size() - n_last_zero);
            if (!significand.empty() && significand.back() == '.')
                significand.pop_back();
        }
        return significand;
    }
    void normalize_scale() {
        if (point >= 0) {
            const int n_scale = (int)significand.size() - point;
            if (n_scale > (int)scale) {
                point += (int)scale;
                scale = 0;
            } else {
                scale -= (size_t)n_scale;
                point = -1;
            }
        }
    }
    void fill_zero(size_t n) { significand.append(n, '0'); }
};

enum class NumErr { None, Point, Comma };

struct NumericParser {
    size_t digit_length = 0;
    bool is_first_digit = true, has_comma = false, has_hanging_point = false;
    NumErr error_state = NumErr::None;
    StringNumber total, subtotal, tmp;

    void clear() {
        digit_length = 0;
        is_first_digit = true;
        has_comma = false;
        has_hanging_point = false;
        error_state = NumErr::None;
        total.clear();
        subtotal.clear();
        tmp.clear();
    }
    static bool char_to_num(char32_t c, int& n) {
        static const std::unordered_map<char32_t, int> m = {
            {U'〇', 0},  {U'一', 1},   {U'二', 2}, {U'三', 3},  {U'四', 4},  {U'五', 5},  {U'六', 6},
            {U'七', 7},  {U'八', 8},   {U'九', 9}, {U'十', -1}, {U'百', -2}, {U'千', -3}, {U'万', -4},
            {U'億', -8}, {U'兆', -12}, {U'0', 0},  {U'1', 1},   {U'2', 2},   {U'3', 3},   {U'4', 4},
            {U'5', 5},   {U'6', 6},    {U'7', 7},  {U'8', 8},   {U'9', 9},
        };
        auto it = m.find(c);
        if (it == m.end())
            return false;
        n = it->second;
        return true;
    }
    bool append(char32_t c) {
        if (c == U'.') {
            has_hanging_point = true;
            if (is_first_digit) {
                error_state = NumErr::Point;
                return false;
            }
            if (has_comma && !check_comma()) {
                error_state = NumErr::Comma;
                return false;
            }
            if (!tmp.set_point()) {
                error_state = NumErr::Point;
                return false;
            }
            has_comma = false;
            return true;
        }
        if (c == U',') {
            if (!check_comma()) {
                error_state = NumErr::Comma;
                return false;
            }
            has_comma = true;
            digit_length = 0;
            return true;
        }
        int n;
        if (!char_to_num(c, n))
            return false;
        if (n >= -3 && n < 0) { // is_small_unit
            tmp.shift_scale(-n);
            if (!subtotal.add(tmp))
                return false;
            tmp.clear();
            is_first_digit = true;
            digit_length = 0;
            has_comma = false;
        } else if (n < -3) { // is_large_unit
            if (!subtotal.add(tmp) || subtotal.is_zero())
                return false;
            subtotal.shift_scale(-n);
            if (!total.add(subtotal))
                return false;
            subtotal.clear();
            tmp.clear();
            is_first_digit = true;
            digit_length = 0;
            has_comma = false;
        } else {
            tmp.append(n);
            is_first_digit = false;
            digit_length++;
            has_hanging_point = false;
        }
        return true;
    }
    bool done() {
        const bool ret = subtotal.add(tmp) && total.add(subtotal);
        if (has_hanging_point) {
            error_state = NumErr::Point;
            return false;
        }
        if (has_comma && digit_length != 3) {
            error_state = NumErr::Comma;
            return false;
        }
        return ret;
    }
    std::string get_normalized() { return total.get_normalized(); }
    bool check_comma() const {
        if (is_first_digit)
            return false;
        if (!has_comma)
            return digit_length <= 3 && !tmp.is_zero() && !tmp.is_all_zero;
        return digit_length == 3;
    }
};

} // namespace

// ---- Sudachi ----------------------------------------------------------------------------------------------

struct Sudachi::Impl {
    Dict dict;
    CharacterCategory cc;
    // DefaultInputTextPlugin
    std::unordered_map<char32_t, std::string> norm;                // per character (oracle table)
    std::map<std::pair<char32_t, char32_t>, std::string> rewrite2; // rewrite.def two-character replacements
    // ProlongedSoundMarkPlugin (sudachi.json)
    std::set<char32_t> psm = {U'ー', U'-', U'⁓', U'〜', U'〰'};
    // IgnoreYomiganaPlugin (sudachi.json)
    std::set<char32_t> lbr = {U'(', U'（'}, rbr = {U')', U'）'};
    size_t max_yomigana = 4;
    // MeCabOovPlugin
    struct CategoryInfo {
        bool invoke = false, group = false;
        uint32_t length = 0;
    };
    struct Oov {
        int16_t left_id, right_id, cost;
        uint16_t pos_id;
    };
    std::map<uint32_t, CategoryInfo> categories;
    std::map<uint32_t, std::vector<Oov>> oov_list;
    // SimpleOovPlugin (sudachi.json)
    Oov simple{5968, 5968, 3857, 0};
    // JoinNumericPlugin / JoinKatakanaOovPlugin (sudachi.json)
    uint16_t numeric_pos = 0, katakana_oov_pos = 0;
    size_t katakana_min_length = 3;
    bool ok = false;

    void rewrite_input(InputBuffer& in) const {
        std::vector<Edit> edits;
        std::vector<char32_t> cps;
        std::vector<size_t> offs;
        // DefaultInputTextPlugin::rewrite_impl (replace_fast / replace_slow: identical for this rewrite.def, whose
        // keys are all two characters with no key a prefix of another -- checked at load)
        decode_utf8(in.modified, cps, offs);
        for (size_t i = 0; i < cps.size(); i++) {
            const size_t b = offs[i];
            if (i + 1 < cps.size()) {
                auto it = rewrite2.find({cps[i], cps[i + 1]});
                if (it != rewrite2.end()) {
                    const size_t e = i + 2 < cps.size() ? offs[i + 2] : in.modified.size();
                    edits.push_back({b, e, it->second});
                    i++;
                    continue;
                }
            }
            auto nt = norm.find(cps[i]);
            if (nt != norm.end()) {
                const size_t e = i + 1 < cps.size() ? offs[i + 1] : in.modified.size();
                edits.push_back({b, e, nt->second});
            }
        }
        in.commit(edits);
        // ProlongedSoundMarkPlugin: [marks]{2,} -> "ー"
        decode_utf8(in.modified, cps, offs);
        for (size_t i = 0; i < cps.size();) {
            size_t j = i;
            while (j < cps.size() && psm.count(cps[j]))
                j++;
            if (j - i >= 2) {
                edits.push_back({offs[i], j < cps.size() ? offs[j] : in.modified.size(), "ー"});
                i = j;
            } else
                i = j > i ? j : i + 1;
        }
        in.commit(edits);
        // IgnoreYomiganaPlugin: [KANJI]([lbr][HIRAGANA|KATAKANA]{1,4}[rbr]) -> drop group 1
        decode_utf8(in.modified, cps, offs);
        auto off = [&](size_t i) { return i < cps.size() ? offs[i] : in.modified.size(); };
        for (size_t i = 0; i + 4 <= cps.size();) { // kanji, bracket, >= 1 reading character, bracket
            bool m = (cc.get(cps[i]) & C_KANJI) && lbr.count(cps[i + 1]);
            size_t k = 0;
            if (m) {
                while (i + 2 + k < cps.size() && (cc.get(cps[i + 2 + k]) & (C_HIRAGANA | C_KATAKANA)))
                    k++;
                m = k >= 1 && k <= max_yomigana && i + 2 + k < cps.size() && rbr.count(cps[i + 2 + k]);
            }
            if (m) {
                edits.push_back({off(i + 1), off(i + 3 + k), ""});
                i += 3 + k;
            } else
                i++;
        }
        in.commit(edits);
    }

    // MeCabOovPlugin::provide_oov_gen
    void mecab_oov(const InputBuffer& in, size_t offset, bool other, std::vector<Node>& out) const {
        const size_t char_len = in.cat_continuity[offset];
        if (char_len == 0)
            return;
        const uint32_t cat = in.cat[offset];
        for (int bit = 0; bit < 32; bit++) { // CategoryType::iter: named single flags in bit order
            const uint32_t ctype = 1u << bit;
            if (!(cat & ctype))
                continue;
            auto ci = categories.find(ctype);
            if (ci == categories.end())
                continue;
            if (!ci->second.invoke && other)
                continue;
            size_t llength = char_len;
            auto ol = oov_list.find(ctype);
            if (ol == oov_list.end())
                continue;
            auto push = [&](size_t end) {
                for (const auto& o : ol->second) {
                    Node n;
                    n.begin = (uint16_t)offset;
                    n.end = (uint16_t)end;
                    n.left_id = (uint16_t)o.left_id;
                    n.right_id = (uint16_t)o.right_id;
                    n.cost = o.cost;
                    n.word_id = OOV_FLAG | o.pos_id;
                    out.push_back(n);
                }
            };
            if (ci->second.group) {
                push(offset + char_len);
                llength--;
            }
            for (uint32_t i = 1; i <= ci->second.length; i++) {
                const size_t sublength = std::min(offset + i, in.chars.size()) - offset; // char_distance
                if (sublength > llength)
                    break;
                push(offset + sublength);
            }
        }
    }

    // SimpleOovPlugin::provide_oov
    void simple_oov(const InputBuffer& in, size_t offset, bool other, std::vector<Node>& out) const {
        if (other)
            return;
        Node n;
        n.begin = (uint16_t)offset;
        n.end = (uint16_t)(offset + in.word_candidate_length(offset));
        n.left_id = (uint16_t)simple.left_id;
        n.right_id = (uint16_t)simple.right_id;
        n.cost = simple.cost;
        n.word_id = OOV_FLAG | simple.pos_id;
        out.push_back(n);
    }

    // StatefulTokenizer::build_lattice (+ insert_oovs / provide_oovs)
    void build_lattice(const InputBuffer& in, Lattice& lat) const {
        lat.reset(in.chars.size());
        std::vector<Node> buf;
        for (size_t ch = 0; ch < in.chars.size(); ch++) {
            if (!lat.has_previous_node(ch))
                continue;
            bool created = false;
            dict.lookup(in.modified, in.c2b[ch], [&](uint32_t entry, size_t end) {
                if (end < in.modified.size() && !in.can_bow(end))
                    return;
                Node n;
                int16_t l, r, c;
                dict.word_param(entry, l, r, c);
                n.begin = (uint16_t)ch;
                n.end = (uint16_t)in.b2c[end];
                n.left_id = (uint16_t)l;
                n.right_id = (uint16_t)r;
                n.cost = c;
                n.word_id = entry;
                created = true;
                lat.insert(n, dict);
            });
            auto provide = [&](int which) {
                buf.clear();
                if (which == 0)
                    mecab_oov(in, ch, created, buf);
                else
                    simple_oov(in, ch, created, buf);
                for (const auto& n : buf) {
                    created = true;
                    lat.insert(n, dict);
                }
            };
            if (in.can_oov_bow(ch)) {
                provide(0);
                provide(1);
            }
            if (!created)
                provide(1);
            if (!created)
                throw std::runtime_error("sudachi: EOS isn't connected to BOS");
        }
        lat.connect_eos(dict);
    }

    ResultNode result_node(const InputBuffer& in, const Node& n, int32_t total) const {
        ResultNode r;
        r.inner = n;
        r.total_cost = total;
        r.begin_bytes = in.c2b[n.begin];
        r.end_bytes = in.c2b[n.end];
        if (n.is_oov()) { // WordInfo::new_oov: every string is the current-text slice
            r.pos_id = (int)(n.word_id & 0xFFFF);
            r.headword = r.reading = r.normalized = in.curr_slice_c(n.begin, n.end);
        } else {
            r.pos_id = dict.pos_id(n.word_id);
            r.headword = dict.headword(n.word_id);
            r.reading = dict.reading(n.word_id);
            r.normalized = dict.normalized_form(n.word_id);
        }
        return r;
    }

    // analysis/node.rs concat_nodes
    void concat_nodes(std::vector<ResultNode>& path, size_t begin, size_t end, const std::string* normalized) const {
        ResultNode r;
        for (size_t i = begin; i < end; i++) {
            r.headword += path[i].headword;
            r.reading += path[i].reading;
        }
        if (normalized)
            r.normalized = *normalized;
        else
            for (size_t i = begin; i < end; i++)
                r.normalized += path[i].normalized;
        r.pos_id = path[begin].pos_id;
        r.inner.begin = path[begin].inner.begin;
        r.inner.end = path[end - 1].inner.end;
        r.inner.left_id = r.inner.right_id = 0xFFFF;
        r.inner.cost = INT16_MAX;
        r.inner.word_id = OOV_FLAG | (uint32_t)r.pos_id;
        r.total_cost = path[end - 1].total_cost;
        r.begin_bytes = path[begin].begin_bytes;
        r.end_bytes = path[end - 1].end_bytes;
        path[begin] = r;
        path.erase(path.begin() + (long)begin + 1, path.begin() + (long)end);
    }

    // analysis/node.rs concat_oov_nodes
    void concat_oov_nodes(std::vector<ResultNode>& path, size_t begin, size_t end, uint16_t pos_id,
                          const InputBuffer& in, const Lattice& lat) const {
        const size_t byte_begin = path[begin].begin_bytes, byte_end = path[end - 1].end_bytes;
        int32_t total = 0;
        if (const Node* ex = lat.minimum_node(path[begin].inner.begin, path[end - 1].inner.end, &total)) {
            ResultNode r = result_node(in, *ex, total);
            r.begin_bytes = byte_begin;
            r.end_bytes = byte_end;
            path[begin] = r;
            path.erase(path.begin() + (long)begin + 1, path.begin() + (long)end);
            return;
        }
        ResultNode r;
        for (size_t i = begin; i < end; i++)
            r.headword += path[i].headword;
        r.reading = r.normalized = r.headword;
        r.pos_id = pos_id;
        r.inner.begin = path[begin].inner.begin;
        r.inner.end = path[end - 1].inner.end;
        r.inner.left_id = r.inner.right_id = 0xFFFF;
        r.inner.cost = INT16_MAX;
        r.inner.word_id = OOV_FLAG | pos_id;
        r.total_cost = path[end - 1].total_cost;
        r.begin_bytes = byte_begin;
        r.end_bytes = byte_end;
        path[begin] = r;
        path.erase(path.begin() + (long)begin + 1, path.begin() + (long)end);
    }

    // plugin/path_rewrite/join_numeric.rs JoinNumericPlugin::concat (enableNormalize = true)
    void numeric_concat(std::vector<ResultNode>& path, size_t begin, size_t end, NumericParser& parser) const {
        if (path[begin].pos_id != numeric_pos)
            return;
        const std::string normalized = parser.get_normalized();
        if (end - begin > 1 || normalized != path[begin].normalized)
            concat_nodes(path, begin, end, &normalized);
    }

    // JoinNumericPlugin::rewrite_gen
    void join_numeric(const InputBuffer& in, std::vector<ResultNode>& path) const {
        long begin_idx = -1;
        bool comma_as_digit = true, period_as_digit = true;
        NumericParser parser;
        long i = -1;
        while (i < (long)path.size() - 1) {
            i++;
            const ResultNode& node = path[(size_t)i];
            const uint32_t ctypes = in.cat_of_range(node.inner.begin, node.inner.end);
            const std::string s = node.normalized;
            if ((ctypes & (C_NUMERIC | C_KANJINUMERIC)) || (comma_as_digit && s == ",") ||
                (period_as_digit && s == ".")) {
                if (begin_idx < 0) {
                    parser.clear();
                    begin_idx = i;
                }
                std::vector<char32_t> cps;
                std::vector<size_t> offs;
                decode_utf8(s, cps, offs);
                for (char32_t c : cps) {
                    if (!parser.append(c)) {
                        if (begin_idx >= 0) {
                            if (parser.error_state == NumErr::Comma) {
                                comma_as_digit = false;
                                i = begin_idx - 1;
                            } else if (parser.error_state == NumErr::Point) {
                                period_as_digit = false;
                                i = begin_idx - 1;
                            }
                            begin_idx = -1;
                        }
                        break;
                    }
                }
                continue;
            }
            const char32_t c = s.size() == 1 ? (char32_t)(unsigned char)s[0] : (char32_t)0x10FFFF; // char::MAX
            if (begin_idx >= 0) {
                if (parser.done()) {
                    numeric_concat(path, (size_t)begin_idx, (size_t)i, parser);
                    i = begin_idx + 1;
                } else {
                    const std::string& ss = path[(size_t)i - 1].normalized;
                    if ((parser.error_state == NumErr::Comma && ss == ",") ||
                        (parser.error_state == NumErr::Point && ss == ".")) {
                        numeric_concat(path, (size_t)begin_idx, (size_t)i - 1, parser);
                        i = begin_idx + 2;
                    }
                }
            }
            begin_idx = -1;
            if (!comma_as_digit && c != U',')
                comma_as_digit = true;
            if (!period_as_digit && c != U'.')
                period_as_digit = true;
        }
        if (begin_idx >= 0) {
            const size_t len = path.size();
            if (parser.done())
                numeric_concat(path, (size_t)begin_idx, len, parser);
            else {
                const std::string& ss = path[len - 1].normalized;
                if ((parser.error_state == NumErr::Comma && ss == ",") ||
                    (parser.error_state == NumErr::Point && ss == "."))
                    numeric_concat(path, (size_t)begin_idx, len - 1, parser);
            }
        }
    }

    // plugin/path_rewrite/join_katakana_oov.rs JoinKatakanaOovPlugin::rewrite_gen
    void join_katakana_oov(const InputBuffer& in, const Lattice& lat, std::vector<ResultNode>& path) const {
        auto is_katakana = [&](const ResultNode& n) {
            return (in.cat_of_range(n.inner.begin, n.inner.end) & C_KATAKANA) != 0;
        };
        auto can_oov_bow = [&](const ResultNode& n) { return !(in.cat[n.inner.begin] & C_NOOOVBOW); };
        size_t i = 0;
        for (;;) {
            if (i >= path.size())
                break;
            const ResultNode& node = path[i];
            const bool shorter = (size_t)(node.inner.end - node.inner.begin) < katakana_min_length;
            if (!(node.inner.is_oov() || shorter) || !is_katakana(node)) {
                i++;
                continue;
            }
            long b = (long)i - 1;
            for (;;) {
                if (b < 0)
                    break;
                if (!is_katakana(path[(size_t)b])) {
                    b++;
                    break;
                }
                b--;
            }
            size_t begin = b < 0 ? 0 : (size_t)b;
            size_t end = i + 1;
            for (;;) {
                if (end >= path.size())
                    break;
                if (!is_katakana(path[end]))
                    break;
                end++;
            }
            while (begin != end && !can_oov_bow(path[begin]))
                begin++;
            if (end - begin > 1) {
                concat_oov_nodes(path, begin, end, katakana_oov_pos, in, lat);
                i = begin + 1;
            }
            i++;
        }
    }

    std::vector<SudachiMorpheme> tokenize(const std::string& text) const { // StatefulTokenizer::do_tokenize
        InputBuffer in;
        in.start(text);
        rewrite_input(in);
        in.build(cc);
        if (in.modified.empty())
            return {};
        Lattice lat;
        build_lattice(in, lat);
        std::vector<ResultNode> path;
        for (const NodeIdx& id : lat.top_path()) // resolve_best_path
            path.push_back(result_node(in, lat.ends_full[id.end][id.index], lat.ends[id.end][id.index].total_cost));
        join_numeric(in, path);
        join_katakana_oov(in, lat, path);
        std::vector<SudachiMorpheme> out;
        for (const auto& r : path)
            out.push_back({in.orig_slice(r.begin_bytes, r.end_bytes), r.reading});
        return out;
    }
};

Sudachi::Sudachi() : d_(new Impl) {}
Sudachi::~Sudachi() = default;
bool Sudachi::loaded() const {
    return d_->ok;
}

bool Sudachi::load(const std::string& dir, std::string* err) {
    try {
        const uint16_t probe = 1;
        if (*(const uint8_t*)&probe != 1)
            throw std::runtime_error("sudachi: big-endian hosts are not supported");
        Impl& d = *d_;
        d.dict.load(dir + "/system.dic");
        const auto chardef = read_lines(dir + "/char.def");
        d.cc.load(chardef);
        // DefaultInputTextPlugin::read_rewrite_lists. The per-character table (pokka_ja_sudachi_norm.h) folds in
        // this file's ignore list, so it must be the rewrite.def that table was generated against.
        {
            std::ifstream f(std::filesystem::u8path(dir + "/rewrite.def"), std::ios::binary);
            const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            static const char* hexd = "0123456789abcdef";
            std::string hex;
            for (uint8_t b : crispasr::sha::sha256((const uint8_t*)raw.data(), raw.size())) {
                hex += hexd[b >> 4];
                hex += hexd[b & 15];
            }
            if (hex != sudachi_norm::kRewriteDefSha256)
                throw std::runtime_error("sudachi: rewrite.def is not the one pokka_ja_sudachi_norm.h was generated "
                                         "from (sha256 " +
                                         hex + ")");
        }
        std::map<std::string, std::string> keys;
        for (const auto& raw : read_lines(dir + "/rewrite.def")) {
            const std::string line = trim(raw);
            if (line.empty() || line[0] == '#')
                continue;
            const auto cols = split_ws(line);
            if (cols.size() == 1) {
                if (utf8_len(cols[0]) != 1)
                    throw std::runtime_error("sudachi: rewrite.def: " + cols[0] + " is not character");
                continue; // ignore-normalize characters: already in the generated per-character table
            }
            if (cols.size() != 2)
                throw std::runtime_error("sudachi: rewrite.def: invalid line '" + line + "'");
            if (keys.count(cols[0]))
                throw std::runtime_error("sudachi: rewrite.def: " + cols[0] + " is already defined");
            keys[cols[0]] = cols[1];
        }
        for (const auto& kv : keys) {
            std::vector<char32_t> cps;
            std::vector<size_t> offs;
            decode_utf8(kv.first, cps, offs);
            if (cps.size() != 2) // the matching in rewrite_input relies on it (leftmost-longest == anchored-earliest)
                throw std::runtime_error("sudachi: rewrite.def: replacement key '" + kv.first +
                                         "' is not two characters");
            d.rewrite2[{cps[0], cps[1]}] = kv.second;
        }
        for (int i = 0; i < sudachi_norm::kRows; i++)
            d.norm[sudachi_norm::rows()[i].cp] = sudachi_norm::rows()[i].out;
        // MeCabOovPlugin::read_character_property (char.def) + read_oov (unk.def)
        for (const auto& raw : chardef) {
            const std::string line = trim(raw);
            if (line.empty() || line[0] == '#' || line.compare(0, 2, "0x") == 0)
                continue;
            const auto cols = split_ws(line);
            if (cols.size() < 4)
                throw std::runtime_error("sudachi: char.def: invalid line '" + line + "'");
            uint32_t t;
            if (!parse_cat(cols[0], t))
                throw std::runtime_error("sudachi: char.def: invalid type " + cols[0]);
            if (d.categories.count(t))
                throw std::runtime_error("sudachi: char.def: multiple definition for " + cols[0]);
            d.categories[t] = {cols[1] == "1", cols[2] == "1", (uint32_t)std::stoul(cols[3])};
        }
        for (const auto& raw : read_lines(dir + "/unk.def")) {
            const std::string line = trim(raw);
            if (line.empty() || line[0] == '#')
                continue;
            std::vector<std::string> cols;
            size_t s = 0;
            for (;;) {
                const size_t c = line.find(',', s);
                cols.push_back(line.substr(s, c == std::string::npos ? std::string::npos : c - s));
                if (c == std::string::npos)
                    break;
                s = c + 1;
            }
            if (cols.size() < 10)
                throw std::runtime_error("sudachi: unk.def: invalid line '" + line + "'");
            uint32_t t;
            if (!parse_cat(cols[0], t) || !d.categories.count(t))
                throw std::runtime_error("sudachi: unk.def: " + cols[0] + " is undefined in char definition");
            const int pos = d.dict.pos_index({cols[4], cols[5], cols[6], cols[7], cols[8], cols[9]});
            if (pos < 0) // UserPosMode::Forbid
                throw std::runtime_error("sudachi: unk.def: unknown POS in '" + line + "'");
            Impl::Oov o{(int16_t)std::stoi(cols[1]), (int16_t)std::stoi(cols[2]), (int16_t)std::stoi(cols[3]),
                        (uint16_t)pos};
            if (o.left_id > d.dict.num_left || o.right_id > d.dict.num_right)
                throw std::runtime_error("sudachi: unk.def: connection id out of range");
            d.oov_list[t].push_back(o);
        }
        auto pos_of = [&](std::vector<std::string> p) {
            const int id = d.dict.pos_index(p);
            if (id < 0)
                throw std::runtime_error("sudachi: POS " + p[0] + "," + p[1] + " is not in the dictionary");
            return (uint16_t)id;
        };
        d.simple.pos_id = pos_of({"補助記号", "一般", "*", "*", "*", "*"});
        d.numeric_pos = pos_of({"名詞", "数詞", "*", "*", "*", "*"});
        d.katakana_oov_pos = pos_of({"名詞", "普通名詞", "一般", "*", "*", "*"});
        for (char32_t b : {U'(', U'（', U')', U'）'}) // IgnoreYomigana: a bracket never continues the reading run
            if (d.cc.get(b) & (C_HIRAGANA | C_KATAKANA))
                throw std::runtime_error("sudachi: char.def puts a bracket in the yomigana class");
        d.ok = true;
        return true;
    } catch (const std::exception& e) {
        if (err)
            *err = e.what();
        d_->ok = false;
        return false;
    }
}

std::vector<SudachiMorpheme> Sudachi::tokenize(const std::string& text) const {
    if (!d_->ok)
        throw std::runtime_error("sudachi: dictionary not loaded");
    return d_->tokenize(text);
}

std::string Sudachi::normalize(const std::string& text) const {
    InputBuffer in;
    in.start(text);
    d_->rewrite_input(in);
    return in.modified;
}

} // namespace pokka_ja
