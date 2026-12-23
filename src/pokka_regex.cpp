// pokka_regex.cpp -- see pokka_regex.h.

#include "pokka_regex.h"

#include "pokka_unicode.h"

#include <algorithm>
#include <climits>
#include <mutex>
#include <unordered_map>

namespace pokka_re {

namespace {

enum class K { Char, Class, Any, Begin, End, WordB, NotWordB, Group, Concat, Alt, Repeat };

enum ClassKind : uint8_t {
    CK_RANGE,
    CK_DIGIT,
    CK_NOT_DIGIT,
    CK_SPACE,
    CK_NOT_SPACE,
    CK_WORD,
    CK_NOT_WORD,
    CK_EXT_PICT,
    CK_EMOJI_MOD,
    CK_REGIONAL,
    CK_LETTER,
    CK_NUMBER
};

struct ClassItem {
    ClassKind kind;
    uint32_t lo, hi;
};

bool item_has(const ClassItem& it, uint32_t c) {
    switch (it.kind) {
    case CK_RANGE:
        return c >= it.lo && c <= it.hi;
    case CK_DIGIT:
        return pokka_uc::is_decimal(c);
    case CK_NOT_DIGIT:
        return !pokka_uc::is_decimal(c);
    case CK_SPACE:
        return pokka_uc::is_whitespace(c);
    case CK_NOT_SPACE:
        return !pokka_uc::is_whitespace(c);
    case CK_WORD:
        return pokka_uc::is_word(c);
    case CK_NOT_WORD:
        return !pokka_uc::is_word(c);
    case CK_EXT_PICT:
        return pokka_uc::is_extended_pictographic(c);
    case CK_EMOJI_MOD:
        return pokka_uc::is_emoji_modifier(c);
    case CK_REGIONAL:
        return pokka_uc::is_regional_indicator(c);
    case CK_LETTER:
        return pokka_uc::is_letter(c);
    case CK_NUMBER:
        return pokka_uc::is_numeric(c);
    }
    return false;
}

// all code points with the same simple case fold as c (c included)
const std::vector<uint32_t>& fold_orbit(uint32_t c) {
    static std::mutex mu;
    static std::unordered_map<uint32_t, std::vector<uint32_t>> rev; // fold key -> members
    static bool built = false;
    static std::unordered_map<uint32_t, std::vector<uint32_t>> cache;
    std::lock_guard<std::mutex> lk(mu);
    if (!built) {
        for (uint32_t cp = 0; cp < 0x1F000; cp++) {
            uint32_t f = pokka_uc::simple_fold(cp);
            if (f != cp) {
                rev[f].push_back(cp);
            }
        }
        built = true;
    }
    auto it = cache.find(c);
    if (it != cache.end()) {
        return it->second;
    }
    uint32_t key = pokka_uc::simple_fold(c);
    std::vector<uint32_t> o{c};
    if (key != c) {
        o.push_back(key);
    }
    auto r = rev.find(key);
    if (r != rev.end()) {
        for (uint32_t m : r->second) {
            if (std::find(o.begin(), o.end(), m) == o.end()) {
                o.push_back(m);
            }
        }
    }
    return cache.emplace(c, std::move(o)).first->second;
}

} // namespace

struct Node {
    K kind;
    uint32_t ch = 0;
    bool ci = false;
    bool negated = false;
    std::vector<ClassItem> items;
    int group = -1; // capture index, -1 = non-capturing
    int min = 0, max = 0;
    bool greedy = true;
    std::vector<Node*> kids;

    bool class_has(uint32_t c) const {
        bool hit = false;
        if (!ci) {
            for (const auto& it : items) {
                if (item_has(it, c)) {
                    hit = true;
                    break;
                }
            }
        } else {
            for (uint32_t o : fold_orbit(c)) {
                for (const auto& it : items) {
                    if (item_has(it, o)) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    break;
                }
            }
        }
        return negated ? !hit : hit;
    }
    bool char_eq(uint32_t c) const {
        if (c == ch) {
            return true;
        }
        return ci && pokka_uc::simple_fold(c) == pokka_uc::simple_fold(ch);
    }
};

// ---------------------------------------------------------------------------------------------------
// parser
// ---------------------------------------------------------------------------------------------------

struct Parser {
    Regex& re;
    std::u32string p;
    size_t i = 0;
    int ngroups = 1;

    [[noreturn]] void fail(const char* why) const {
        throw std::runtime_error(std::string("pokka_re: ") + why + " at " + std::to_string(i) + " in /" + re.pattern_ +
                                 "/");
    }
    Node* mk(K k) {
        re.pool_.emplace_back(new Node());
        Node* n = re.pool_.back().get();
        n->kind = k;
        return n;
    }
    bool eof() const { return i >= p.size(); }
    uint32_t peek() const { return p[i]; }

    Node* parse_alt(bool& ci) {
        Node* first = parse_concat(ci);
        if (eof() || peek() != '|') {
            return first;
        }
        Node* alt = mk(K::Alt);
        alt->kids.push_back(first);
        while (!eof() && peek() == '|') {
            i++;
            alt->kids.push_back(parse_concat(ci));
        }
        return alt;
    }

    Node* parse_concat(bool& ci) {
        Node* cat = mk(K::Concat);
        while (!eof() && peek() != '|' && peek() != ')') {
            // inline global flag group (?i) applies to the rest of the enclosing group
            if (peek() == '(' && i + 3 < p.size() + 1 && p.compare(i, 4, U"(?i)") == 0) {
                i += 4;
                ci = true;
                continue;
            }
            Node* atom = parse_atom(ci);
            atom = parse_quant(atom);
            cat->kids.push_back(atom);
        }
        return cat;
    }

    uint32_t parse_hex_braced() {
        // after \u or \x, at '{'
        i++;
        uint32_t v = 0;
        size_t nd = 0;
        while (!eof() && peek() != '}') {
            uint32_t c = peek();
            uint32_t d;
            if (c >= '0' && c <= '9') {
                d = c - '0';
            } else if (c >= 'a' && c <= 'f') {
                d = c - 'a' + 10;
            } else if (c >= 'A' && c <= 'F') {
                d = c - 'A' + 10;
            } else {
                fail("bad hex digit");
            }
            v = v * 16 + d;
            i++;
            nd++;
        }
        if (eof() || nd == 0) {
            fail("unterminated \\u{...}");
        }
        i++;
        return v;
    }

    // parses an escape (i at the char after '\'); returns true + item for class escapes, else literal in *lit
    bool parse_escape(uint32_t* lit, ClassItem* item, int* assertion) {
        if (eof()) {
            fail("trailing backslash");
        }
        uint32_t c = p[i++];
        *assertion = 0;
        switch (c) {
        case 'd':
            *item = {CK_DIGIT, 0, 0};
            return true;
        case 'D':
            *item = {CK_NOT_DIGIT, 0, 0};
            return true;
        case 's':
            *item = {CK_SPACE, 0, 0};
            return true;
        case 'S':
            *item = {CK_NOT_SPACE, 0, 0};
            return true;
        case 'w':
            *item = {CK_WORD, 0, 0};
            return true;
        case 'W':
            *item = {CK_NOT_WORD, 0, 0};
            return true;
        case 'b':
            *assertion = 1;
            return false;
        case 'B':
            *assertion = 2;
            return false;
        case 'p': {
            if (eof() || peek() != '{') {
                fail("expected \\p{...}");
            }
            i++;
            std::u32string name;
            while (!eof() && peek() != '}') {
                name.push_back(p[i++]);
            }
            if (eof()) {
                fail("unterminated \\p{");
            }
            i++;
            std::string n = pokka_uc::to_utf8(name);
            if (n == "Extended_Pictographic") {
                *item = {CK_EXT_PICT, 0, 0};
            } else if (n == "Emoji_Modifier") {
                *item = {CK_EMOJI_MOD, 0, 0};
            } else if (n == "Regional_Indicator") {
                *item = {CK_REGIONAL, 0, 0};
            } else if (n == "L" || n == "Letter") {
                *item = {CK_LETTER, 0, 0};
            } else if (n == "N" || n == "Number") {
                *item = {CK_NUMBER, 0, 0};
            } else {
                fail("unsupported \\p{} property");
            }
            return true;
        }
        case 'u':
        case 'x':
            if (!eof() && peek() == '{') {
                *lit = parse_hex_braced();
                return false;
            }
            if (c == 'x' && i + 2 <= p.size()) {
                uint32_t v = 0;
                for (int k = 0; k < 2; k++) {
                    uint32_t h = p[i++];
                    v = v * 16 + (h <= '9' ? h - '0' : (h | 0x20) - 'a' + 10);
                }
                *lit = v;
                return false;
            }
            fail("bad \\u / \\x escape");
        case 'n':
            *lit = '\n';
            return false;
        case 't':
            *lit = '\t';
            return false;
        case 'r':
            *lit = '\r';
            return false;
        default:
            if (pokka_uc::is_ascii_alnum(c)) {
                fail("unsupported escape");
            }
            *lit = c; // escaped metacharacter / punctuation
            return false;
        }
    }

    Node* parse_class(bool ci) {
        // at the char after '['
        Node* n = mk(K::Class);
        n->ci = ci;
        if (!eof() && peek() == '^') {
            n->negated = true;
            i++;
        }
        bool first = true;
        while (true) {
            if (eof()) {
                fail("unterminated class");
            }
            uint32_t c = peek();
            if (c == ']' && !first) {
                i++;
                break;
            }
            if (c == '[') {
                fail("nested classes are not supported");
            }
            first = false;
            uint32_t lo;
            if (c == '\\') {
                i++;
                ClassItem it{};
                int as = 0;
                if (parse_escape(&lo, &it, &as)) {
                    n->items.push_back(it);
                    continue;
                }
                if (as) {
                    fail("assertion inside class");
                }
            } else {
                lo = c;
                i++;
            }
            // range?
            if (i + 1 < p.size() && peek() == '-' && p[i + 1] != ']') {
                i++;
                uint32_t hi;
                if (peek() == '\\') {
                    i++;
                    ClassItem it{};
                    int as = 0;
                    if (parse_escape(&hi, &it, &as) || as) {
                        fail("class escape as range end");
                    }
                } else {
                    hi = p[i++];
                }
                if (hi < lo) {
                    fail("reversed range");
                }
                n->items.push_back({CK_RANGE, lo, hi});
            } else {
                n->items.push_back({CK_RANGE, lo, lo});
            }
        }
        return n;
    }

    Node* parse_atom(bool& ci) {
        uint32_t c = p[i];
        if (c == '(') {
            i++;
            int g = -1;
            bool inner_ci = ci;
            if (!eof() && peek() == '?') {
                i++;
                if (!eof() && peek() == ':') {
                    i++;
                } else if (i + 1 < p.size() && peek() == 'i' && p[i + 1] == ':') {
                    i += 2;
                    inner_ci = true;
                } else {
                    fail("unsupported group syntax");
                }
            } else {
                g = ngroups++;
            }
            Node* inner = parse_alt(inner_ci);
            if (eof() || peek() != ')') {
                fail("missing )");
            }
            i++;
            Node* grp = mk(K::Group);
            grp->group = g;
            grp->kids.push_back(inner);
            return grp;
        }
        if (c == '[') {
            i++;
            return parse_class(ci);
        }
        if (c == '.') {
            i++;
            return mk(K::Any);
        }
        if (c == '^') {
            i++;
            return mk(K::Begin);
        }
        if (c == '$') {
            i++;
            return mk(K::End);
        }
        if (c == '*' || c == '+' || c == '?' || c == '{') {
            if (c == '{' && !looks_like_counted()) {
                i++;
                Node* n = mk(K::Char);
                n->ch = c;
                n->ci = ci;
                return n;
            }
            fail("quantifier without operand");
        }
        if (c == '\\') {
            i++;
            uint32_t lit = 0;
            ClassItem it{};
            int as = 0;
            if (parse_escape(&lit, &it, &as)) {
                Node* n = mk(K::Class);
                n->ci = ci;
                n->items.push_back(it);
                return n;
            }
            if (as == 1) {
                return mk(K::WordB);
            }
            if (as == 2) {
                return mk(K::NotWordB);
            }
            Node* n = mk(K::Char);
            n->ch = lit;
            n->ci = ci;
            return n;
        }
        i++;
        Node* n = mk(K::Char);
        n->ch = c;
        n->ci = ci;
        return n;
    }

    bool looks_like_counted() const {
        // `{n}`, `{n,}`, `{n,m}` at i
        size_t j = i + 1;
        size_t nd = 0;
        while (j < p.size() && p[j] >= '0' && p[j] <= '9') {
            j++;
            nd++;
        }
        if (!nd || j >= p.size()) {
            return false;
        }
        if (p[j] == '}') {
            return true;
        }
        if (p[j] != ',') {
            return false;
        }
        j++;
        while (j < p.size() && p[j] >= '0' && p[j] <= '9') {
            j++;
        }
        return j < p.size() && p[j] == '}';
    }

    int parse_int() {
        int v = 0;
        while (!eof() && peek() >= '0' && peek() <= '9') {
            v = v * 10 + (int)(peek() - '0');
            i++;
        }
        return v;
    }

    Node* parse_quant(Node* atom) {
        while (!eof()) {
            uint32_t c = peek();
            int mn, mx;
            if (c == '*') {
                mn = 0;
                mx = INT_MAX;
                i++;
            } else if (c == '+') {
                mn = 1;
                mx = INT_MAX;
                i++;
            } else if (c == '?') {
                mn = 0;
                mx = 1;
                i++;
            } else if (c == '{' && looks_like_counted()) {
                i++;
                mn = parse_int();
                if (peek() == '}') {
                    mx = mn;
                } else {
                    i++; // ','
                    mx = (peek() == '}') ? INT_MAX : parse_int();
                }
                i++; // '}'
            } else {
                break;
            }
            Node* r = mk(K::Repeat);
            r->min = mn;
            r->max = mx;
            if (!eof() && peek() == '?') {
                r->greedy = false;
                i++;
            }
            r->kids.push_back(atom);
            atom = r;
        }
        return atom;
    }
};

Regex::Regex(const std::string& utf8_pattern) : pattern_(utf8_pattern) {
    Parser ps{*this, pokka_uc::from_utf8(utf8_pattern)};
    bool ci = false;
    root_ = ps.parse_alt(ci);
    if (!ps.eof()) {
        ps.fail("unbalanced )");
    }
    n_groups_ = (size_t)ps.ngroups;
}

Regex::~Regex() = default;

// ---------------------------------------------------------------------------------------------------
// matcher: recursive backtracking with an explicit continuation chain
// ---------------------------------------------------------------------------------------------------

namespace {

enum class FK { Accept, SeqRest, GroupEnd, RepIter };

struct Frame {
    FK kind;
    const Node* node;
    int idx; // SeqRest: next child; GroupEnd: group; RepIter: iteration count done
    int aux; // GroupEnd: start pos; RepIter: pos at iteration start
    const Frame* next;
};

struct Ctx {
    const std::u32string& s;
    std::vector<std::pair<int, int>>& caps;
    int end = -1;
    long steps = 0;
};

bool match(const Node* n, int pos, const Frame* k, Ctx& cx);

bool cont(const Frame* k, int pos, Ctx& cx) {
    switch (k->kind) {
    case FK::Accept:
        cx.end = pos;
        return true;
    case FK::SeqRest: {
        const Node* seq = k->node;
        if (k->idx >= (int)seq->kids.size()) {
            return cont(k->next, pos, cx);
        }
        Frame f{FK::SeqRest, seq, k->idx + 1, 0, k->next};
        return match(seq->kids[k->idx], pos, &f, cx);
    }
    case FK::GroupEnd: {
        auto saved = cx.caps[k->idx];
        cx.caps[k->idx] = {k->aux, pos};
        if (cont(k->next, pos, cx)) {
            return true;
        }
        cx.caps[k->idx] = saved;
        return false;
    }
    case FK::RepIter: {
        const Node* r = k->node;
        int count = k->idx;
        // an empty iteration beyond the minimum cannot make progress: stop iterating here
        if (pos == k->aux && count > r->min) {
            return false;
        }
        auto try_more = [&]() {
            if (count >= r->max) {
                return false;
            }
            Frame f{FK::RepIter, r, count + 1, pos, k->next};
            return match(r->kids[0], pos, &f, cx);
        };
        if (count < r->min) {
            return try_more();
        }
        if (r->greedy) {
            return try_more() || cont(k->next, pos, cx);
        }
        return cont(k->next, pos, cx) || try_more();
    }
    }
    return false;
}

bool word_at(const std::u32string& s, int pos) {
    return pos >= 0 && pos < (int)s.size() && pokka_uc::is_word(s[pos]);
}

bool match(const Node* n, int pos, const Frame* k, Ctx& cx) {
    if (++cx.steps > 50'000'000) {
        throw std::runtime_error("pokka_re: backtracking limit exceeded");
    }
    const auto& s = cx.s;
    switch (n->kind) {
    case K::Char:
        if (pos < (int)s.size() && n->char_eq(s[pos])) {
            return cont(k, pos + 1, cx);
        }
        return false;
    case K::Class:
        if (pos < (int)s.size() && n->class_has(s[pos])) {
            return cont(k, pos + 1, cx);
        }
        return false;
    case K::Any:
        if (pos < (int)s.size() && s[pos] != '\n') {
            return cont(k, pos + 1, cx);
        }
        return false;
    case K::Begin:
        return pos == 0 && cont(k, pos, cx);
    case K::End:
        return pos == (int)s.size() && cont(k, pos, cx);
    case K::WordB:
    case K::NotWordB: {
        bool b = word_at(s, pos - 1) != word_at(s, pos);
        if ((n->kind == K::WordB) != b) {
            return false;
        }
        return cont(k, pos, cx);
    }
    case K::Group: {
        if (n->group < 0) {
            return match(n->kids[0], pos, k, cx);
        }
        Frame f{FK::GroupEnd, n, n->group, pos, k};
        return match(n->kids[0], pos, &f, cx);
    }
    case K::Concat: {
        Frame f{FK::SeqRest, n, 0, 0, k};
        return cont(&f, pos, cx);
    }
    case K::Alt:
        for (const Node* a : n->kids) {
            if (match(a, pos, k, cx)) {
                return true;
            }
        }
        return false;
    case K::Repeat: {
        const Node* c = n->kids[0];
        if (c->kind == K::Char || c->kind == K::Class || c->kind == K::Any) {
            // single-code-point operand: count the run, then try the continuation (no per-char recursion)
            int run = 0;
            while (run < n->max && pos + run < (int)s.size()) {
                uint32_t ch = s[pos + run];
                bool ok = c->kind == K::Char ? c->char_eq(ch) : c->kind == K::Class ? c->class_has(ch) : ch != '\n';
                if (!ok) {
                    break;
                }
                run++;
            }
            if (run < n->min) {
                return false;
            }
            if (n->greedy) {
                for (int j = run; j >= n->min; j--) {
                    if (cont(k, pos + j, cx)) {
                        return true;
                    }
                }
            } else {
                for (int j = n->min; j <= run; j++) {
                    if (cont(k, pos + j, cx)) {
                        return true;
                    }
                }
            }
            return false;
        }
        Frame f{FK::RepIter, n, 0, -1, k};
        // count 0 "iteration boundary" at pos: reuse RepIter logic with a sentinel start (-1 never equals pos)
        return cont(&f, pos, cx);
    }
    }
    return false;
}

} // namespace

bool Regex::search(const std::u32string& hay, size_t start, Match& m) const {
    for (size_t s = start; s <= hay.size(); s++) {
        std::vector<std::pair<int, int>> caps(n_groups_, {-1, -1});
        Ctx cx{hay, caps};
        Frame acc{FK::Accept, nullptr, 0, 0, nullptr};
        if (match(root_, (int)s, &acc, cx)) {
            caps[0] = {(int)s, cx.end};
            m.groups = std::move(caps);
            return true;
        }
    }
    return false;
}

bool Regex::is_match(const std::u32string& hay) const {
    Match m;
    return search(hay, 0, m);
}

std::vector<Match> Regex::find_all(const std::u32string& hay) const {
    // Rust regex 1.x: non-overlapping; an empty match may not start where the previous match ended.
    std::vector<Match> out;
    size_t at = 0;
    int last_end = -1;
    while (at <= hay.size()) {
        Match m;
        if (!search(hay, at, m)) {
            break;
        }
        if (m.start() == m.end() && m.end() == last_end) {
            at = (size_t)m.end() + 1;
            continue;
        }
        last_end = m.end();
        at = (size_t)(m.end() > m.start() ? m.end() : m.end() + 1);
        out.push_back(std::move(m));
    }
    return out;
}

std::u32string Regex::replace_all(const std::u32string& hay,
                                  const std::function<std::u32string(const Match&)>& repl) const {
    auto ms = find_all(hay);
    if (ms.empty()) {
        return hay;
    }
    std::u32string out;
    out.reserve(hay.size());
    int last = 0;
    for (const auto& m : ms) {
        out.append(hay, last, m.start() - last);
        out += repl(m);
        last = m.end();
    }
    out.append(hay, last, std::u32string::npos);
    return out;
}

std::u32string Regex::replace_all(const std::u32string& hay, const std::u32string& literal) const {
    return replace_all(hay, [&](const Match&) { return literal; });
}

} // namespace pokka_re
