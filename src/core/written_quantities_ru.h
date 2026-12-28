// core/written_quantities_ru.h — Russian amounts, units, dates, times, years and ordinals as words.
//
// Russian counts in three forms ("1 рубль, 2 рубля, 5 рублей"), and years and days are ordinals in the case of their
// sentence ("в 1987 году", "6 января"). That case is taken from what is written: "году", "века", "-го", the month.
// After "около", "более", "до" and such a number is in the genitive ("около восьмисот человек"). Any other bare number
// stays in figures: a TTS model may know its case better, and core/num2words_ru.h can read it after this.

#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/num2words_ru.h"

namespace core_quantities_ru {

inline bool digit(const std::string& t, size_t i) {
    return i < t.size() && t[i] >= '0' && t[i] <= '9';
}

inline bool in_word(const std::string& t, size_t i) {
    return i < t.size() && (std::isalnum((unsigned char)t[i]) || (unsigned char)t[i] >= 0x80);
}

inline bool at(const std::string& t, size_t i, const std::string& s) {
    return i <= t.size() && t.compare(i, s.size(), s) == 0;
}

inline bool listed(const char* list, const std::string& w) {
    return !w.empty() && std::strstr(list, (" " + w + " ").c_str());
}

inline std::string word_at(const std::string& t, size_t i) {
    size_t e = i;
    while (in_word(t, e))
        e++;
    return i < t.size() ? t.substr(i, e - i) : std::string();
}

inline bool ends(const std::string& w, const char* s) {
    const size_t n = std::strlen(s);
    return w.size() >= n && w.compare(w.size() - n, n, s) == 0;
}

// "1987" with the ending of "седьмого" ("ого"), "седьмой" ("ый"), "седьмом" ("ом") ...; "" for a number without one here.
inline std::string ordinal(int64_t n, const std::string& ending) {
    static const char* below20[] = {"",          "перв",       "втор",      "трет",        "четвёрт",
                                    "пят",       "шест",       "седьм",     "восьм",       "девят",
                                    "десят",     "одиннадцат", "двенадцат", "тринадцат",   "четырнадцат",
                                    "пятнадцат", "шестнадцат", "семнадцат", "восемнадцат", "девятнадцат"};
    static const char* tens[] = {"",          "",           "двадцат",   "тридцат",     "сороков",
                                 "пятидесят", "шестидесят", "семидесят", "восьмидесят", "девяност"};
    static const char* hundreds[] = {"",        "сот",      "двухсот", "трёхсот",   "четырёхсот",
                                     "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"};
    std::string stem;
    int64_t last = 0;
    if (n <= 0 || n > 9999)
        return "";
    if (n % 100 != 0 && n % 100 < 20) {
        last = n % 100;
        stem = below20[last];
    } else if (n % 10 != 0) {
        last = n % 10;
        stem = below20[last];
    } else if (n % 100 != 0) {
        last = n % 100;
        stem = tens[last / 10];
    } else if (n % 1000 != 0) {
        last = n % 1000;
        stem = hundreds[last / 100];
    } else if (n <= 2000) {
        last = n;
        stem = n == 1000 ? "тысячн" : "двухтысячн";
    } else {
        return "";
    }
    std::string front = n > last ? core_num2words_ru::cardinal(n - last) + " " : "";
    if (n < 2000 && at(front, 0, "одна тысяча"))
        front = front.substr(std::strlen("одна "));
    if (last == 3) // третий, третья, третье, третьего
        return front + "трет" +
               (ending == "ый"    ? "ий"
                : ending == "ая"  ? "ья"
                : ending == "ое"  ? "ье"
                : ending == "ого" ? "ьего"
                : ending == "ом"  ? "ьем"
                : ending == "ому" ? "ьему"
                : ending == "ым"  ? "ьим"
                : ending == "ых"  ? "ьих"
                                  : "ьей");
    const bool stressed = last == 2 || last == 6 || last == 7 || last == 8 || last == 40;
    return front + stem + (ending == "ый" && stressed ? "ой" : ending);
}

// "восьмисот", "двадцати пяти", "сорока тысяч"; `feminine`: "одной", not "одного".
inline std::string genitive(int64_t n, bool feminine = false) {
    static const char* below20[] = {"ноля",       "одного",      "двух",       "трёх",         "четырёх",
                                    "пяти",       "шести",       "семи",       "восьми",       "девяти",
                                    "десяти",     "одиннадцати", "двенадцати", "тринадцати",   "четырнадцати",
                                    "пятнадцати", "шестнадцати", "семнадцати", "восемнадцати", "девятнадцати"};
    static const char* tens[] = {
        "",         "", "двадцати", "тридцати", "сорока", "пятидесяти", "шестидесяти", "семидесяти", "восьмидесяти",
        "девяноста"};
    static const char* hundreds[] = {"",        "ста",      "двухсот", "трёхсот",   "четырёхсот",
                                     "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"};
    if (n < 20)
        return feminine && n == 1 ? "одной" : below20[n < 0 ? 0 : n];
    std::string out;
    const auto add = [&](const std::string& w) { out += (out.empty() ? "" : " ") + w; };
    const auto group = [&](int64_t v, const char* one, const char* many, bool she) {
        if (v == 1)
            add(one);
        else if (v)
            add(genitive(v, she) + " " + (core_num2words_ru::detail::plural_form(v) == 0 ? one : many));
    };
    group(n / 1000000000, "миллиарда", "миллиардов", false);
    group(n / 1000000 % 1000, "миллиона", "миллионов", false);
    group(n / 1000 % 1000, "тысячи", "тысяч", true);
    n %= 1000;
    if (n >= 100)
        add(hundreds[n / 100]);
    n %= 100;
    if (n >= 20) {
        add(tens[n / 10]);
        n %= 10;
    }
    if (n)
        add(genitive(n, feminine));
    return out;
}

// A noun after a number: for 1, for 2 to 4, for 5 and more.
struct counted {
    const char *symbol, *one, *few, *many;
    bool feminine;
    const char* form(int64_t n) const {
        const int f = core_num2words_ru::detail::plural_form(n);
        return f == 0 ? one : f == 1 ? few : many;
    }
};

// The longest first. No "с" and no "В": both are prepositions, too.
inline const std::vector<counted>& units() {
    static const std::vector<counted> table = {
        {"км/ч", "километр в час", "километра в час", "километров в час", false},
        {"м/с", "метр в секунду", "метра в секунду", "метров в секунду", false},
        {"кв. м", "квадратный метр", "квадратных метра", "квадратных метров", false},
        {"кв.м", "квадратный метр", "квадратных метра", "квадратных метров", false},
        {"км²", "квадратный километр", "квадратных километра", "квадратных километров", false},
        {"м²", "квадратный метр", "квадратных метра", "квадратных метров", false},
        {"м³", "кубический метр", "кубических метра", "кубических метров", false},
        {"°C", "градус Цельсия", "градуса Цельсия", "градусов Цельсия", false},
        {"°С", "градус Цельсия", "градуса Цельсия", "градусов Цельсия", false}, // a Cyrillic С
        {"°", "градус", "градуса", "градусов", false},
        {"%", "процент", "процента", "процентов", false},
        {"кВт·ч", "киловатт-час", "киловатт-часа", "киловатт-часов", false},
        {"кВт", "киловатт", "киловатта", "киловатт", false},
        {"Вт", "ватт", "ватта", "ватт", false},
        {"ГГц", "гигагерц", "гигагерца", "гигагерц", false},
        {"МГц", "мегагерц", "мегагерца", "мегагерц", false},
        {"кГц", "килогерц", "килогерца", "килогерц", false},
        {"Гц", "герц", "герца", "герц", false},
        {"ГБ", "гигабайт", "гигабайта", "гигабайт", false},
        {"МБ", "мегабайт", "мегабайта", "мегабайт", false},
        {"ТБ", "терабайт", "терабайта", "терабайт", false},
        {"дБ", "децибел", "децибела", "децибел", false},
        {"км", "километр", "километра", "километров", false},
        {"см", "сантиметр", "сантиметра", "сантиметров", false},
        {"мм", "миллиметр", "миллиметра", "миллиметров", false},
        {"кг", "килограмм", "килограмма", "килограммов", false},
        {"мг", "миллиграмм", "миллиграмма", "миллиграммов", false},
        {"мл", "миллилитр", "миллилитра", "миллилитров", false},
        {"мин", "минута", "минуты", "минут", true},
        {"сек", "секунда", "секунды", "секунд", true},
        {"га", "гектар", "гектара", "гектаров", false},
        {"м", "метр", "метра", "метров", false},
        {"г", "грамм", "грамма", "граммов", false},
        {"л", "литр", "литра", "литров", false},
        {"т", "тонна", "тонны", "тонн", true},
        {"ч", "час", "часа", "часов", false},
    };
    return table;
}

struct money {
    counted big, coin;
};

inline const std::vector<money>& currencies() {
    static const std::vector<money> table = {
        {{"₽", "рубль", "рубля", "рублей", false}, {"", "копейка", "копейки", "копеек", true}},
        {{"руб.", "рубль", "рубля", "рублей", false}, {"", "копейка", "копейки", "копеек", true}},
        {{"руб", "рубль", "рубля", "рублей", false}, {"", "копейка", "копейки", "копеек", true}},
        {{"€", "евро", "евро", "евро", false}, {"", "цент", "цента", "центов", false}},
        {{"$", "доллар", "доллара", "долларов", false}, {"", "цент", "цента", "центов", false}},
        {{"£", "фунт", "фунта", "фунтов", false}, {"", "пенс", "пенса", "пенсов", false}},
    };
    return table;
}

inline const std::vector<counted>& scales() {
    static const std::vector<counted> table = {
        {"тыс.", "тысяча", "тысячи", "тысяч", true},
        {"млн", "миллион", "миллиона", "миллионов", false},
        {"млрд", "миллиард", "миллиарда", "миллиардов", false},
        {"трлн", "триллион", "триллиона", "триллионов", false},
    };
    return table;
}

struct number {
    std::string whole, fraction; // digits
    size_t end = 0;
    bool grouped = false; // "40 000"
    int64_t value() const { return std::atoll(whole.c_str()); }
};

// "1 250,50"
inline number read_number(const std::string& t, size_t i) {
    number n;
    size_t group = 0; // digits since the last space: "1987 200" are two numbers
    while (i < t.size()) {
        if (digit(t, i)) {
            n.whole += t[i++];
            group++;
        } else if (t[i] == ' ' && group <= 3 && n.whole[0] != '0' && digit(t, i + 1) && digit(t, i + 2) &&
                   digit(t, i + 3) && !digit(t, i + 4)) {
            i++;
            group = 0;
            n.grouped = true;
        } else {
            break;
        }
    }
    if (i < t.size() && t[i] == ',' && digit(t, i + 1))
        for (i++; digit(t, i);)
            n.fraction += t[i++];
    n.end = i;
    return n;
}

// 1 and 2 in the gender of the noun: 'm' один, 'f' одна, 'a' одну (accusative), 'n' одно.
inline std::string cardinal(int64_t v, char gender) {
    std::string w = core_num2words_ru::cardinal(v);
    if (v < 2000 && at(w, 0, "одна тысяча")) // "тысяча двести", as people say it
        w = w.substr(std::strlen("одна "));
    if (gender != 'm' && v % 100 != 11 && v % 100 != 12) {
        if (v % 10 == 1 && ends(w, "один"))
            w = w.substr(0, w.size() - std::strlen("один")) + (gender == 'f'   ? "одна"
                                                               : gender == 'a' ? "одну"
                                                                               : "одно");
        else if (v % 10 == 2 && gender != 'n' && ends(w, "два"))
            w = w.substr(0, w.size() - std::strlen("два")) + "две";
    }
    return w;
}

// The number and its noun: "двадцать пять квадратных метров", "семь с половиной процентов", "две целых три десятых литра".
inline std::string count(const number& n, const counted* noun, bool after_genitive = false, bool feminine = false) {
    const char gender = feminine || (noun && noun->feminine) ? 'f' : 'm';
    const std::string gap = noun ? " " : "";
    const int64_t v = n.value();
    if (n.fraction.empty() && after_genitive)
        return genitive(v, gender == 'f') + gap +
               (!noun                                            ? ""
                : core_num2words_ru::detail::plural_form(v) == 0 ? noun->few
                                                                 : noun->many);
    if (n.fraction.empty())
        return cardinal(v, gender) + gap + (noun ? noun->form(v) : "");
    if (n.fraction == "5" && v == 1)
        return (gender == 'f' ? "полторы" : "полтора") + gap + (noun ? noun->few : "");
    if (n.fraction == "5" && v > 1 && noun)
        return cardinal(v, gender) + " с половиной" + gap + (noun ? noun->form(v) : "");
    const auto part = [](int64_t x, const char* one, const char* many) {
        return cardinal(x, 'f') + " " + (core_num2words_ru::detail::plural_form(x) == 0 ? one : many);
    };
    const int64_t f = std::atoll(n.fraction.c_str());
    std::string w = part(v, "целая", "целых") + " ";
    switch (n.fraction.size()) {
    case 1:
        w += part(f, "десятая", "десятых");
        break;
    case 2:
        w += part(f, "сотая", "сотых");
        break;
    case 3:
        w += part(f, "тысячная", "тысячных");
        break;
    default:
        w = core_num2words_ru::cardinal(v) + " запятая " + core_num2words_ru::detail::digits_each(n.fraction);
    }
    return w + gap + (noun ? noun->few : "");
}

inline std::string money_words(const number& n, const money& m, bool after_genitive = false) {
    if (n.fraction.size() != 2)
        return count(n, &m.big, after_genitive);
    number whole = n, coins;
    whole.fraction.clear();
    coins.whole = n.fraction;
    const bool none = n.value() == 0 && coins.value() > 0;
    return (none ? "" : count(whole, &m.big)) + (none || !coins.value() ? "" : " ") +
           (coins.value() ? count(coins, &m.coin) : "");
}

// A currency or unit at `i`, not as the start of a word.
template <typename T, typename F>
inline const T* find(const std::vector<T>& table, const std::string& t, size_t i, F symbol) {
    for (const T& c : table) {
        const std::string s = symbol(c);
        const bool letters = in_word(s, s.size() - 1) && (unsigned char)s[0] >= 0xd0 && (unsigned char)s[0] <= 0xd1;
        if (at(t, i, s) && !(letters && in_word(t, i + s.size())))
            return &c;
    }
    return nullptr;
}

inline const char* month(int m) {
    static const char* names[] = {"января", "февраля", "марта",    "апреля",  "мая",    "июня",
                                  "июля",   "августа", "сентября", "октября", "ноября", "декабря"};
    return names[m - 1];
}

// Behind a year: " года", " г." and such are part of what was read.
inline size_t after_year(const std::string& t, size_t i) {
    for (const char* s : {" года", " г.", " г"})
        if (at(t, i, s) && !in_word(t, i + std::strlen(s)))
            return i + std::strlen(s) -
                   (ends(s, ".") && t.find_first_not_of(" \n", i + std::strlen(s)) == std::string::npos);
    return i;
}

inline bool year_like(const number& n) {
    return n.fraction.empty() && n.whole.size() == 4 && (n.whole[0] == '1' || n.whole[0] == '2');
}

// "06.01.2026", "6/1/2026", "2026-01-06", "6 января 2026 г." as "шестого января две тысячи двадцать шестого года".
inline bool read_date(const std::string& t, size_t& i, std::string& out) {
    std::vector<int> v;
    std::vector<size_t> width;
    size_t p = i;
    char mark = 0;
    while (digit(t, p) && v.size() < 4) {
        const size_t from = p;
        while (digit(t, p))
            p++;
        v.push_back(p - from > 4 ? -1 : std::atoi(t.substr(from, p - from).c_str()));
        width.push_back(p - from);
        if (p >= t.size() || !std::strchr("./-", t[p]) || (mark && t[p] != mark) || !digit(t, p + 1))
            break;
        mark = t[p++];
    }
    int day = 0, mon = 0, year = 0;
    if (v.size() == 3 && width[2] == 4 && width[0] <= 2 && mark != '-') {
        day = v[0], mon = v[1], year = v[2];
    } else if (v.size() == 3 && width[0] == 4 && mark == '-') {
        day = v[2], mon = v[1], year = v[0];
    } else if (v.size() == 1 && width[0] <= 2 && p < t.size() && t[p] == ' ') {
        const std::string w = word_at(t, p + 1);
        for (int m = 1; m <= 12; m++)
            if (w == month(m))
                mon = m;
        if (!mon)
            return false;
        day = v[0];
        p += 1 + w.size();
        if (p < t.size() && t[p] == ' ' && digit(t, p + 1)) {
            const number n = read_number(t, p + 1);
            if (year_like(n)) {
                year = (int)n.value();
                p = n.end;
            }
        }
    }
    if (day < 1 || day > 31 || mon < 1 || mon > 12 || in_word(t, p))
        return false;
    out += ordinal(day, "ого") + " " + month(mon);
    if (year) {
        const std::string y = ordinal(year, "ого");
        out += " " + (y.empty() ? core_num2words_ru::cardinal(year) : y) + " года";
        p = after_year(t, p);
    }
    i = p;
    return true;
}

// The ending of an ordinal before "год", "века", "году" ...; "" before anything else.
inline std::string ending_before(const std::string& noun) {
    static const char* table[][2] = {{"год", "ый"},   {"века", "ого"}, {"года", "ого"}, {"году", "ом"},
                                     {"веке", "ом"},  {"годом", "ым"}, {"век", "ый"},   {"веком", "ым"},
                                     {"веку", "ому"}, {"годов", "ых"}, {"годы", "ые"}};
    for (const auto& row : table)
        if (noun == row[0])
            return row[1];
    return "";
}

// "XX век", "в XIX веке"
inline int roman(const std::string& s) {
    static const char* tens[] = {"", "X", "XX"};
    static const char* ones[] = {"", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"};
    for (int v = 1; v < 30; v++)
        if (s == std::string(tens[v / 10]) + ones[v % 10])
            return v;
    return 0;
}

// What the word behind a number says about its gender: "книга", "книги", "книгу", "окно"; 'm' for all others.
inline char gender_of(const std::string& w, int64_t v) {
    if (w.size() < 6 ||
        listed(" или для при это его она они оно мне три все его еще ещё если где также когда между после"
               " перед только более может была было были мужчина мужчины раза дня ",
               w))
        return 'm';
    if (v % 10 == 2)
        return ends(w, "ы") || ends(w, "и") || ends(w, "ые") || ends(w, "ие") ? 'f' : 'm';
    return ends(w, "а") || ends(w, "я")   ? 'f'
           : ends(w, "у") || ends(w, "ю") ? 'a'
           : ends(w, "о") || ends(w, "е") ? 'n'
                                          : 'm';
}

inline std::string read(const std::string& input) {
    std::string t;
    for (size_t i = 0; i < input.size(); i++) { // no-break spaces
        const size_t n = at(input, i, "\xc2\xa0") ? 2 : at(input, i, "\xe2\x80\xaf") ? 3 : 0;
        t += n ? ' ' : input[i];
        i += n ? n - 1 : 0;
    }
    const auto unit_symbol = [](const counted& c) { return c.symbol; };
    const auto money_symbol = [](const money& m) { return m.big.symbol; };
    std::string out, before; // the word in front
    for (size_t i = 0; i < t.size();) {
        const bool starts = i == 0 || !in_word(t, i - 1);
        if (!starts || (digit(t, i) && i > 1 && std::strchr(".,:/", t[i - 1]) && digit(t, i - 2))) {
            out += t[i++];
            continue;
        }
        if (!digit(t, i)) {
            size_t len = 0;
            if (at(t, i, "№") || at(t, i, "§")) {
                const bool number_sign = at(t, i, "№");
                len = std::strlen(number_sign ? "№" : "§");
                len += i + len < t.size() && t[i + len] == ' ';
                if (digit(t, i + len)) {
                    before = number_sign ? "номер" : "параграф";
                    out += before + " ";
                    i += len;
                    continue;
                }
            }
            const money* m = find(currencies(), t, i, money_symbol);
            if (m && std::strchr("$\xe2\xc2", t[i]) && digit(t, i + std::strlen(m->big.symbol))) { // "$3,50"
                const number n = read_number(t, i + std::strlen(m->big.symbol));
                const counted* s =
                    n.end < t.size() && t[n.end] == ' ' ? find(scales(), t, n.end + 1, unit_symbol) : nullptr;
                out += s ? count(n, s) + " " + m->big.many : money_words(n, *m);
                i = s ? n.end + 1 + std::strlen(s->symbol) : n.end;
                continue;
            }
            const std::string w = word_at(t, i);
            if (w.empty()) {
                if (t[i] != ' ')
                    before.clear();
                out += t[i++];
                continue;
            }
            const int century = roman(w);
            const size_t next = i + w.size() + 1;
            const std::string ending = century && t[next - 1] == ' ' ? ending_before(word_at(t, next)) : "";
            out += ending.empty() ? w : ordinal(century, ending);
            before = w;
            i += w.size();
            continue;
        }
        const std::string previous = before;
        before.clear();
        if (read_date(t, i, out))
            continue;
        const bool gen = listed(" около более менее больше меньше свыше от до из без для после Около Более Менее Больше"
                                " Меньше Свыше От До Из Без Для После ",
                                previous);
        const number n = read_number(t, i);
        const int64_t v = n.value();
        if (n.whole.size() > 12) {
            out += t.substr(i, n.end - i);
            i = n.end;
            continue;
        }
        // "14:30", "9:05", "14:00"; "3:1"
        if (n.fraction.empty() && n.end - i <= 2 && n.end < t.size() && t[n.end] == ':' && digit(t, n.end + 1)) {
            const number b = read_number(t, n.end + 1);
            const bool time = b.end == n.end + 3 && v < 25 && b.value() < 60 && b.fraction.empty();
            if (b.end >= t.size() || t[b.end] != ':') {
                const bool from = time && (gen || previous == "с" || previous == "С"); // "с девяти пятнадцати"
                const auto say = [&](int64_t x) { return from ? genitive(x) : core_num2words_ru::cardinal(x); };
                out += say(v);
                static const counted hours = {"", "час", "часа", "часов", false};
                if (!time)
                    out += " " + core_num2words_ru::cardinal(b.value()); // "три два"
                else if (b.value() == 0)
                    out += std::string(" ") + (!from ? hours.form(v) : v == 1 || v == 21 ? hours.few : hours.many);
                else
                    out += (b.value() < 10 ? from ? " ноля " : " ноль " : " ") + say(b.value());
                i = b.end;
                continue;
            }
        }
        // "5-й", "3-я", "2-го", "1990-х"
        if (n.fraction.empty() && n.end < t.size() && t[n.end] == '-') {
            static const char* table[][2] = {{"й", "ый"},  {"ый", "ый"},  {"ой", "ый"},  {"я", "ая"},    {"ая", "ая"},
                                             {"е", "ое"},  {"ое", "ое"},  {"го", "ого"}, {"ого", "ого"}, {"м", "ом"},
                                             {"ом", "ом"}, {"му", "ому"}, {"х", "ых"},   {"ых", "ых"}};
            const std::string w = word_at(t, n.end + 1);
            std::string found;
            for (const auto& row : table)
                if (w == row[0])
                    found = ordinal(v, row[1]);
            if (w == "ти" || w == "и" || w == "ми" || (w == "х" && v >= 2 && v <= 4)) // "20-ти", "3-х"
                found = genitive(v);
            if (!found.empty()) {
                out += found;
                i = n.end + 1 + w.size();
                if (at(t, i, " гг.")) { // "в 1960-х гг."
                    out += previous == "в" || previous == "В" ? " годах" : " годов";
                    i += std::strlen(" гг.");
                }
                continue;
            }
        }
        const size_t next = n.end + (n.end < t.size() && t[n.end] == ' ');
        const std::string noun = next > n.end ? word_at(t, next) : "";
        // "в 1987 году", "19 века", but "2 года"
        std::string ending = ending_before(noun);
        if (noun == "году" && listed(" к К по По ", previous)) // "к 1976 году"
            ending = "ому";
        if (n.fraction.empty() && v >= 100 && noun == "г" && at(t, next, "г.")) { // grams have no full stop
            const bool in = previous == "в" || previous == "В";
            const std::string y = ordinal(v, in ? "ом" : "ого");
            if (!y.empty()) {
                out += y + (in ? " году" : " года");
                i = next + std::strlen("г.");
                if (t.find_first_not_of(" \n", i) == std::string::npos)
                    out += '.';
                continue;
            }
        }
        if (!ending.empty() && n.fraction.empty() && (at(noun, 0, "год") ? year_like(n) : v >= 5 && v < 30)) {
            const std::string y = ordinal(v, ending);
            if (!y.empty()) {
                out += y;
                i = n.end;
                continue;
            }
        }
        if (const counted* s = find(scales(), t, next, unit_symbol)) { // "3,5 млн руб."
            out += count(n, s, gen);
            i = next + std::strlen(s->symbol);
            const money* m = i < t.size() && t[i] == ' ' ? find(currencies(), t, i + 1, money_symbol) : nullptr;
            if (m) {
                out += std::string(" ") + m->big.many;
                i += 1 + std::strlen(m->big.symbol);
            }
            continue;
        }
        const money* m = find(currencies(), t, next, money_symbol);
        const counted* u = m ? nullptr : find(units(), t, next, unit_symbol);
        if (m || u) {
            const std::string symbol = m ? m->big.symbol : u->symbol;
            out += m ? money_words(n, *m, gen) : count(n, u, gen || (previous == "с" && symbol == "%"));
            i = next + symbol.size();
            if (ends(symbol, ".") && t.find_first_not_of(" \n", i) == std::string::npos)
                out += '.'; // it is the full stop, too
            else if (!ends(symbol, ".") && (symbol == "мин" || symbol == "сек") && at(t, i, ". "))
                i++;
            continue;
        }
        i = n.end;
        const char gender = gender_of(noun, v);
        if (n.end < t.size() && t[n.end] == '.' && digit(t, n.end + 1)) { // "версия 2.0", but "802.11n" as written
            const number b = read_number(t, n.end + 1);
            const bool plain = !in_word(t, b.end);
            out += plain ? core_num2words_ru::cardinal(v) + " точка " + core_num2words_ru::cardinal(b.value())
                         : t.substr(n.end - n.whole.size(), b.end - n.end + n.whole.size());
            i = b.end;
        } else if (!n.fraction.empty()) {
            out += count(n, nullptr, false, gender_of(noun, 2) == 'f');
        } else if (n.whole.size() > 1 && n.whole[0] == '0') {
            out += core_num2words_ru::detail::digits_each(n.whole);
        } else if (gen && !in_word(t, n.end)) {
            out += genitive(v, ends(noun, "ы") || ends(noun, "и"));
        } else if (gender != 'm' && (v % 10 == 1 || v % 10 == 2)) {
            out += cardinal(v, gender);
        } else {
            out +=
                n.grouped || previous == "номер" || previous == "параграф" ? core_num2words_ru::cardinal(v) : n.whole;
        }
    }
    return out;
}

} // namespace core_quantities_ru
