// core/written_quantities.h — "120 km/h", "14:30", "24/12/2025", "$3.50", "50 %", "§ 5" and "siglo XX" with words.
//
// For the built-in pronunciation rules and models that need words. Runs before core/num2words_*.h: it writes the
// words around the figures and leaves the figures to them. English, German, French, Spanish,
// Italian and Portuguese; inside, a language is one letter: e, d, f, s, i, p.

#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "core/spoken_symbols.h"

namespace core_quantities {

inline bool digit(const std::string& t, size_t i) {
    return i < t.size() && t[i] >= '0' && t[i] <= '9';
}

inline bool in_word(const std::string& t, size_t i) {
    return i < t.size() && (std::isalnum((unsigned char)t[i]) || (unsigned char)t[i] >= 0x80);
}

inline bool at(const std::string& t, size_t i, const char* s) {
    return t.compare(i, std::strlen(s), s) == 0;
}

// The digits from `i`, at most `most`; -1 and no change of `i` without any, or with more.
inline int read_int(const std::string& t, size_t& i, size_t most) {
    size_t e = i;
    while (digit(t, e))
        e++;
    if (e == i || e - i > most)
        return -1;
    const int v = std::atoi(t.substr(i, e - i).c_str());
    i = e;
    return v;
}

struct number {
    std::string text;  // as written
    std::string whole; // before the decimal mark
    std::string cents; // two decimals
    bool fraction = false;
    size_t end = 0;
    bool one() const { return text == "1"; }
};

// "1,250.50" in English, "1.250,50" in the others, "1 250" also except in German.
inline number read_number(const std::string& t, size_t i, char lang) {
    const char mark = lang == 'e' ? '.' : ',';
    number n;
    size_t p = i;
    auto group = [&](size_t q) {
        return q < t.size() && (t[q] == (mark == '.' ? ',' : '.') || (t[q] == ' ' && lang != 'e' && lang != 'd')) &&
               digit(t, q + 1) && digit(t, q + 2) && digit(t, q + 3) && !digit(t, q + 4);
    };
    while (digit(t, p) || group(p))
        p++;
    n.whole = t.substr(i, p - i);
    if (p < t.size() && t[p] == mark && digit(t, p + 1)) {
        const size_t d = ++p;
        while (digit(t, p))
            p++;
        n.fraction = true;
        if (p - d == 2)
            n.cents = t.substr(d, 2);
    }
    n.text = t.substr(i, p - i);
    n.end = p;
    return n;
}

struct unit {
    const char* symbol;
    const char *en, *en_many, *de, *fr, *es; // nullptr: not in that language
    const char *it, *it_many, *pt;
    const char* name(char lang) const {
        return lang == 'e' ? en : lang == 'd' ? de : lang == 'f' ? fr : lang == 's' ? es : lang == 'i' ? it : pt;
    }
};

// The longest first. French, Spanish and Portuguese get an "s" for more than one; "/" separates "kilomètre(s)/heure".
inline const std::vector<unit>& units() {
    static const std::vector<unit> table = {
        {"km/h", "kilometer per hour", "kilometers per hour", "Kilometer pro Stunde", "kilomètre/ par heure",
         "kilómetro/ por hora", "chilometro all'ora", "chilometri all'ora", "quilômetro/ por hora"},
        {"m/s", "meter per second", "meters per second", "Meter pro Sekunde", "mètre/ par seconde",
         "metro/ por segundo", "metro al secondo", "metri al secondo", "metro/ por segundo"},
        {"km²", "square kilometer", "square kilometers", "Quadratkilometer", "kilomètre/ carré/",
         "kilómetro/ cuadrado/", "chilometro quadrato", "chilometri quadrati", "quilômetro/ quadrado/"},
        {"m²", "square meter", "square meters", "Quadratmeter", "mètre/ carré/", "metro/ cuadrado/", "metro quadrato",
         "metri quadrati", "metro/ quadrado/"},
        {"m³", "cubic meter", "cubic meters", "Kubikmeter", "mètre/ cube/", "metro/ cúbico/", "metro cubo",
         "metri cubi", "metro/ cúbico/"},
        {"qm", nullptr, nullptr, "Quadratmeter", nullptr, nullptr, nullptr, nullptr, nullptr},
        {"mph", "mile per hour", "miles per hour", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {"kWh", "kilowatt hour", "kilowatt hours", "Kilowattstunden", "kilowattheure/", "kilovatio/ hora",
         "chilowattora", "chilowattora", "quilowatt/-hora"},
        {"kW", "kilowatt", "kilowatts", "Kilowatt", "kilowatt/", "kilovatio/", "chilowatt", "chilowatt", "quilowatt/"},
        {"MW", "megawatt", "megawatts", "Megawatt", "mégawatt/", "megavatio/", "megawatt", "megawatt", "megawatt/"},
        {"GHz", "gigahertz", "gigahertz", "Gigahertz", "gigahertz", "gigahercio/", "gigahertz", "gigahertz",
         "gigahertz"},
        {"MHz", "megahertz", "megahertz", "Megahertz", "mégahertz", "megahercio/", "megahertz", "megahertz",
         "megahertz"},
        {"kHz", "kilohertz", "kilohertz", "Kilohertz", "kilohertz", "kilohercio/", "chilohertz", "chilohertz",
         "quilohertz"},
        {"Hz", "hertz", "hertz", "Hertz", "hertz", "hercio/", "hertz", "hertz", "hertz"},
        {"GB", "gigabyte", "gigabytes", "Gigabyte", "gigabyte/", "gigabyte/", "gigabyte", "gigabyte", "gigabyte/"},
        {"Go", nullptr, nullptr, nullptr, "gigaoctet/", nullptr, nullptr, nullptr, nullptr},
        {"MB", "megabyte", "megabytes", "Megabyte", "mégabyte/", "megabyte/", "megabyte", "megabyte", "megabyte/"},
        {"Mo", nullptr, nullptr, nullptr, "mégaoctet/", nullptr, nullptr, nullptr, nullptr},
        {"TB", "terabyte", "terabytes", "Terabyte", "térabyte/", "terabyte/", "terabyte", "terabyte", "terabyte/"},
        {"km", "kilometer", "kilometers", "Kilometer", "kilomètre/", "kilómetro/", "chilometro", "chilometri",
         "quilômetro/"},
        {"cm", "centimeter", "centimeters", "Zentimeter", "centimètre/", "centímetro/", "centimetro", "centimetri",
         "centímetro/"},
        {"mm", "millimeter", "millimeters", "Millimeter", "millimètre/", "milímetro/", "millimetro", "millimetri",
         "milímetro/"},
        {"kg", "kilogram", "kilograms", "Kilogramm", "kilogramme/", "kilogramo/", "chilogrammo", "chilogrammi",
         "quilograma/"},
        {"mg", "milligram", "milligrams", "Milligramm", "milligramme/", "miligramo/", "milligrammo", "milligrammi",
         "miligrama/"},
        {"ml", "milliliter", "milliliters", "Milliliter", "millilitre/", "mililitro/", "millilitro", "millilitri",
         "mililitro/"},
        {"mL", "milliliter", "milliliters", "Milliliter", "millilitre/", "mililitro/", "millilitro", "millilitri",
         "mililitro/"},
        {"cl", nullptr, nullptr, "Zentiliter", "centilitre/", "centilitro/", "centilitro", "centilitri", "centilitro/"},
        {"ha", "hectare", "hectares", "Hektar", "hectare/", nullptr, nullptr, nullptr,
         "hectare/"}, // "5 ha" can be a verb in Spanish
        {"lbs", "pounds", "pounds", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {"lb", "pound", "pounds", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {"oz", "ounce", "ounces", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {"ft", "foot", "feet", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {"min", "minute", "minutes", "Minuten", "minute/", "minuto/", "minuto", "minuti", "minuto/"},
        {"Std", nullptr, nullptr, "Stunden", nullptr, nullptr, nullptr, nullptr, nullptr},
        {"dB", "decibel", "decibels", "Dezibel", "décibel/", "decibelio/", "decibel", "decibel", "decibel"},
        {"m", "meter", "meters", "Meter", "mètre/", "metro/", "metro", "metri", "metro/"},
        {"g", "gram", "grams", "Gramm", "gramme/", "gramo/", "grammo", "grammi", "grama/"},
        {"l", "liter", "liters", "Liter", "litre/", "litro/", "litro", "litri", "litro/"},
        {"L", "liter", "liters", "Liter", "litre/", "litro/", "litro", "litri", "litro/"},
        {"h", "hour", "hours", "Stunden", "heure/", "hora/", "ora", "ore", "hora/"},
        {"W", "watt", "watts", "Watt", "watt/", "vatio/", "watt", "watt", "watt/"},
        {"V", "volt", "volts", "Volt", "volt/", "voltio/", "volt", "volt", "volt/"},
        {"t", nullptr, nullptr, "Tonnen", "tonne/", "tonelada/", "tonnellata", "tonnellate", "tonelada/"},
    };
    return table;
}

inline std::string unit_words(const unit& u, char lang, bool one) {
    if (lang == 'e')
        return one ? u.en : u.en_many;
    std::string w = lang == 'i' && !one ? u.it_many : u.name(lang);
    if (lang == 'd') { // "1 Stunde", "1 Minute", "1 Tonne"
        const bool en = w.size() > 5 && w.compare(w.size() - 2, 2, "en") == 0;
        return one && en ? w.substr(0, w.size() - 1) : w;
    }
    for (size_t p; (p = w.find('/')) != std::string::npos;)
        w.replace(p, 1, one ? "" : "s");
    return w;
}

inline const char* one_word(const std::string& noun, char lang) {
    const auto starts = [&](std::initializer_list<const char*> with) {
        for (const char* w : with)
            if (at(noun, 0, w))
                return true;
        return false;
    };
    switch (lang) {
    case 'e':
        return "one";
    case 'd':
        return noun.size() > 5 && noun.back() == 'e' && !starts({"Giga", "Mega", "Tera"}) ? "eine" : "ein";
    case 'f':
        return starts({"heure", "minute", "tonne"}) ? "une" : "un";
    case 's':
        return starts({"hora", "tonelada"}) ? "una" : "un";
    case 'i':
        return starts({"ora", "tonnellata"}) ? "una" : "un";
    default:
        return starts({"hora", "tonelada"}) ? "uma" : "um";
    }
}

struct money {
    const char* sign;
    const char *en, *en_many, *en_cent, *fr, *es, *es_many, *it, *it_many, *pt, *pt_many;
    std::string many(char lang) const {
        return lang == 'e'   ? en_many
               : lang == 'f' ? fr + std::string("s")
               : lang == 's' ? es_many
               : lang == 'i' ? it_many
                             : pt_many;
    }
};

inline const money* money_at(const std::string& t, size_t i, char lang, size_t& len) {
    static const money table[] = {
        {"€", "euro", "euros", "cent", "euro", "euro", "euros", "euro", "euro", "euro", "euros"},
        {"$", "dollar", "dollars", "cent", "dollar", "dólar", "dólares", "dollaro", "dollari", "dólar", "dólares"},
        {"£", "pound", "pounds", "pence", "livre", "libra", "libras", "sterlina", "sterline", "libra", "libras"},
        {"R$", "", "", "", "", "", "", "", "", "real", "reais"}}; // Portuguese only
    for (const money& m : table)
        if (i < t.size() && at(t, i, m.sign) && (m.en[0] || lang == 'p')) {
            len = std::strlen(m.sign);
            return &m;
        }
    return nullptr;
}

inline bool is_one(const std::string& whole) {
    return whole == "1";
}

// "$3.50" as "3 dollars and 50 cents". German has its own in core/num2words_de.h.
inline std::string money_words(const money& m, const number& n, char lang) {
    const int cents = std::atoi(n.cents.c_str());
    const bool one = is_one(n.whole), none = n.whole == "0" && cents > 0;
    if (lang == 'e') {
        const bool pence = !std::strcmp(m.en_cent, "pence");
        const std::string coins = std::to_string(cents) + " " +
                                  (cents == 1 && pence   ? "penny"
                                   : pence || cents == 1 ? m.en_cent
                                                         : "cents");
        if (none)
            return coins;
        const std::string big = n.whole + " " + (one ? m.en : m.en_many);
        return cents ? big + " and " + coins : big;
    }
    if (lang == 'f') {
        if (none)
            return cents == 1 ? "un centime" : std::to_string(cents) + " centimes";
        const char* un = !std::strcmp(m.fr, "livre") ? "une " : "un ";
        const std::string big = one ? un + std::string(m.fr) : n.whole + " " + m.fr + "s";
        return cents ? big + " " + std::to_string(cents) : big;
    }
    if (lang == 'i') {
        if (none)
            return cents == 1 ? "un centesimo" : std::to_string(cents) + " centesimi";
        const char* un = !std::strcmp(m.it, "sterlina") ? "una " : "un ";
        const std::string big = one ? un + std::string(m.it) : n.whole + " " + m.it_many;
        return cents ? big + " e " + std::to_string(cents) : big;
    }
    if (lang == 'p') {
        const std::string coins = cents == 1 ? "um centavo" : std::to_string(cents) + " centavos";
        if (none)
            return coins;
        const char* um = !std::strcmp(m.pt, "libra") ? "uma " : "um ";
        const std::string big = one ? um + std::string(m.pt) : n.whole + " " + m.pt_many;
        return !cents ? big : big + " e " + (std::strcmp(m.pt, "real") ? std::to_string(cents) : coins);
    }
    if (none)
        return cents == 1 ? "un céntimo" : std::to_string(cents) + " céntimos";
    const char* un = !std::strcmp(m.es, "libra") ? "una " : "un ";
    const std::string big = one ? un + std::string(m.es) : n.whole + " " + m.es_many;
    return cents ? big + " con " + std::to_string(cents) : big;
}

inline std::string month_name(int m, char lang) {
    static const char* en[] = {"January", "February", "March",     "April",   "May",      "June",
                               "July",    "August",   "September", "October", "November", "December"};
    static const char* de[] = {"Januar", "Februar", "März",      "April",   "Mai",      "Juni",
                               "Juli",   "August",  "September", "Oktober", "November", "Dezember"};
    static const char* fr[] = {"janvier", "février", "mars",      "avril",   "mai",      "juin",
                               "juillet", "août",    "septembre", "octobre", "novembre", "décembre"};
    static const char* es[] = {"enero", "febrero", "marzo",      "abril",   "mayo",      "junio",
                               "julio", "agosto",  "septiembre", "octubre", "noviembre", "diciembre"};
    static const char* it[] = {"gennaio", "febbraio", "marzo",     "aprile",  "maggio",   "giugno",
                               "luglio",  "agosto",   "settembre", "ottobre", "novembre", "dicembre"};
    static const char* pt[] = {"janeiro", "fevereiro", "março",    "abril",   "maio",     "junho",
                               "julho",   "agosto",    "setembro", "outubro", "novembro", "dezembro"};
    return (lang == 'e' ? en : lang == 'd' ? de : lang == 'f' ? fr : lang == 's' ? es : lang == 'i' ? it : pt)[m - 1];
}

inline std::string date_words(int day, int month, int year, char lang) {
    const std::string d = std::to_string(day), m = month_name(month, lang), y = std::to_string(year);
    switch (lang) {
    case 'e': {
        const char* th = day / 10 == 1   ? "th"
                         : day % 10 == 1 ? "st"
                         : day % 10 == 2 ? "nd"
                         : day % 10 == 3 ? "rd"
                                         : "th";
        return m + " " + d + th + ", " + y;
    }
    case 'd':
        return d + ". " + m + " " + y;
    case 'f':
        return (day == 1 ? "premier" : d) + " " + m + " " + y;
    case 'i':
        return (day == 1 ? "primo" : d) + " " + m + " " + y;
    case 'p':
        return (day == 1 ? "primeiro" : d) + " de " + m + " de " + y;
    default:
        return (day == 1 ? "primero" : d) + " de " + m + " de " + y;
    }
}

// "2025-12-24", and "24/12/2025"; in English only where it is clear which one is the month.
inline bool read_date(const std::string& t, size_t& i, char lang, std::string& out) {
    size_t p = i;
    int a = read_int(t, p, 4);
    const size_t first = p - i;
    if (a < 0 || p >= t.size() || (t[p] != '-' && t[p] != '/'))
        return false;
    const char mark = t[p++];
    int b = read_int(t, p, 2);
    if (b < 0 || p >= t.size() || t[p] != mark)
        return false;
    const size_t third = ++p;
    int c = read_int(t, p, 4);
    if (c < 0 || in_word(t, p) || (p < t.size() && t[p] == mark))
        return false;
    int day, month, year;
    if (first == 4 && mark == '-' && p - third == 2) {
        year = a, month = b, day = c;
    } else if (first <= 2 && mark == '/' && p - third == 4) {
        year = c, day = a, month = b;
        if (lang == 'e') {
            if (a <= 12 && b <= 12 && a != b)
                return false;
            if (a <= 12)
                day = b, month = a;
        }
    } else {
        return false;
    }
    if (day < 1 || day > 31 || month < 1 || month > 12 || year < 1000)
        return false;
    out += date_words(day, month, year, lang);
    i = p;
    return true;
}

inline bool listed(const char* list, const std::string& w) {
    return !w.empty() && std::strstr(list, (" " + w + " ").c_str());
}

// "7:30" as "7 30", "7:05" as "7 oh 5", "7:00" as "7 o'clock"; "7 Uhr 30", "7 heures 30", "7 y 30", "7 e 30".
// `before`: the word in front.
inline bool read_time(const std::string& t, size_t& i, char lang, const std::string& before, std::string& out) {
    size_t p = i;
    const int hour = read_int(t, p, 2);
    if (hour < 0 || hour > 24)
        return false;
    int minute = 0;
    if (p < t.size() && t[p] == ':' && digit(t, p + 1) && digit(t, p + 2) && !digit(t, p + 3) &&
        !(p + 3 < t.size() && t[p + 3] == ':' && digit(t, p + 4)) && t[p + 1] < '6') {
        minute = std::atoi(t.substr(p + 1, 2).c_str());
        p += 3;
    } else if (lang == 'd' && p < t.size() && t[p] == '.' && digit(t, p + 1) && digit(t, p + 2) && t[p + 1] < '6' &&
               at(t, p + 3, " Uhr") && !in_word(t, p + 7)) { // "14.30 Uhr"
        minute = std::atoi(t.substr(p + 1, 2).c_str());
        p += 3;
    } else if (lang == 'i' && p < t.size() && t[p] == '.' && digit(t, p + 1) && digit(t, p + 2) && t[p + 1] < '6' &&
               !in_word(t, p + 3) && !(p + 3 < t.size() && t[p + 3] == '.' && digit(t, p + 4)) &&
               listed(" ore alle dalle Ore Alle Dalle ", before)) { // "alle 14.30"
        minute = std::atoi(t.substr(p + 1, 2).c_str());
        p += 3;
    } else if (lang == 'p' && p + 2 < t.size() && t[p] == 'h' && digit(t, p + 1) && digit(t, p + 2) && t[p + 1] < '6' &&
               !in_word(t, p + 3)) { // "14h30"
        minute = std::atoi(t.substr(p + 1, 2).c_str());
        p += 3;
    } else if (lang == 'f') { // "14h30", "14 h 30", "14h"
        const size_t h = p < t.size() && t[p] == ' ' ? p + 1 : p;
        if (h >= t.size() || t[h] != 'h')
            return false;
        p = h + 1;
        size_t m = p < t.size() && t[p] == ' ' && h > 0 && t[h - 1] == ' ' ? p + 1 : p;
        if (digit(t, m) && digit(t, m + 1) && !in_word(t, m + 2) && t[m] < '6') {
            minute = std::atoi(t.substr(m, 2).c_str());
            p = m + 2;
        } else if (in_word(t, p)) {
            return false;
        }
    } else {
        return false;
    }
    const std::string h = std::to_string(hour), m = std::to_string(minute);
    i = p;
    switch (lang) {
    case 'd':
        out += h + " Uhr";
        if (at(t, i, " Uhr"))
            i += 4;
        break;
    case 'f':
        out += hour == 1 ? "une heure" : hour == 21 ? "vingt et une heures" : h + " heures";
        break;
    case 's':
        out += hour == 1 ? "una" : hour == 21 ? "veintiuna" : h;
        if (at(t, i, " h") && !in_word(t, i + 2))
            i += t.compare(i, 3, " h.") == 0 && i + 3 < t.size() ? 3 : 2;
        if (minute)
            out += " y";
        break;
    case 'i':
        out += hour == 1 ? "una" : h;
        if (minute)
            out += " e";
        break;
    case 'p':
        out += hour == 1 ? "uma" : hour == 2 ? "duas" : hour == 21 ? "vinte e uma" : hour == 22 ? "vinte e duas" : h;
        if (at(t, i, "h") && !in_word(t, i + 1))
            i++;
        out += minute ? " e" : hour == 1 ? " hora" : " horas";
        break;
    default:
        out += h;
        if (minute == 0) {
            const char next = i + 1 < t.size() && t[i] == ' ' ? t[i + 1] : '\0';
            const char after = i + 2 < t.size() ? t[i + 2] : '\0';
            const bool am_pm = next && std::strchr("aApP", next) && after && std::strchr(".mM", after);
            out += am_pm ? "" : " o'clock";
        } else if (minute < 10) {
            out += " oh";
        }
    }
    if (minute)
        out += " " + m;
    return true;
}

// Value of I to XXXIX, 0 for anything else.
inline int roman(const std::string& s) {
    static const char* tens[] = {"", "X", "XX", "XXX"};
    static const char* ones[] = {"", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"};
    for (int v = 1; v < 40; v++)
        if (s == std::string(tens[v / 10]) + ones[v % 10])
            return v;
    return 0;
}

// "World War II", "Henry VIII", "Kapitel IV", "XIXe siècle", "siglo XX", "XX secolo". `before`: the word in front.
inline bool read_roman(const std::string& t, size_t& i, char lang, const std::string& before, std::string& out) {
    size_t p = i;
    while (p < t.size() && std::strchr("IVX", t[p]))
        p++;
    const int v = p > i ? roman(t.substr(i, p - i)) : 0;
    if (!v)
        return false;
    if (lang == 'f') {
        const char* ends[] = {"ème", "er", "e"};
        for (const char* e : ends)
            if (at(t, p, e) && !in_word(t, p + std::strlen(e))) {
                p += std::strlen(e);
                out += v == 1 ? "premier" : std::to_string(v) + "e";
                i = p;
                return true;
            }
    }
    if (lang == 'i' && !in_word(t, p)) { // "XX secolo", "II guerra mondiale", "secolo XX"
        const bool she = at(t, p, " guerra") || at(t, p, " Guerra");
        if (she || at(t, p, " secolo") || listed(" secolo Secolo ", before)) {
            out += std::to_string(v) + (she ? "ª" : "º");
            i = p;
            return true;
        }
    }
    static const char* kings =
        " Henry Elizabeth Charles George Louis William Edward James Richard Philip Paul Benedict Pius Napoleon Nicholas"
        " Friedrich Wilhelm Ludwig Karl Heinrich Otto Johannes Benedikt Elisabeth Katharina Philipp Leo Felipe Carlos"
        " Alfonso Fernando Enrique Juan Pablo Isabel Luis Benedicto Pío Luigi Enrico Carlo Giovanni Paolo Benedetto Pio"
        " Vittorio Emanuele Filippo Ferdinando Elisabetta João Pedro Afonso Henrique Luís Bento Paulo Filipe ";
    static const char* parts =
        " War Chapter Part Act Phase Type Volume Book Section Stage Class Mark Level Grade Weltkrieg Kapitel Teil Band"
        " Akt Phase Typ Stufe Klasse Artikel Abschnitt chapitre Chapitre tome Tome partie Partie acte Acte phase type"
        " Louis Henri Charles François Napoléon Jean Paul Benoît Pie Philippe siglo Siglo siglos capítulo Capítulo tomo"
        " Tomo parte Parte acto Acto fase Fase tipo Tipo Guerra capitolo Capitolo atto Atto volume Volume classe Classe"
        " século Século séculos capítulos ato Ato ";
    if (in_word(t, p) || (p - i == 1 && !listed(parts, before)))
        return false;
    const bool king = listed(kings, before) && lang != 'f';
    if (!king && !listed(parts, before))
        return false;
    if (p - i == 1 && t[i] == 'I' && lang == 'e' && p < t.size() && t[p] == ' ') // "the War I fought"
        return false;
    const std::string n = std::to_string(v);
    if (king && lang == 'e') {
        const char* th = v / 10 == 1 ? "th" : v % 10 == 1 ? "st" : v % 10 == 2 ? "nd" : v % 10 == 3 ? "rd" : "th";
        out += "the " + n + th;
    } else if (king && lang == 'd') {
        const bool she = before == "Elisabeth" || before == "Katharina";
        out += (she ? "die " : "der ") + n + ".";
        if (p < t.size() && t[p] == '.')
            p++;
    } else if (king && (v <= 10 || lang == 'i')) {
        const bool she = before == "Isabel" || before == "Elisabetta";
        out += n + (she ? "ª" : "º");
    } else {
        out += n;
    }
    i = p;
    return true;
}

// "16:9" as "16 to 9", "1/2" as "one half", "3.5.2" as "3 point 5 point 2".
inline bool read_pair(const std::string& t, size_t& i, char lang, std::string& out) {
    size_t p = i;
    const int a = read_int(t, p, 3);
    if (a < 0 || p >= t.size())
        return false;
    const char mark = t[p];
    size_t q = p + 1;
    if (mark == '.') {
        std::vector<std::string> parts = {t.substr(i, p - i)};
        bool thousands = true;
        while (p < t.size() && t[p] == '.' && digit(t, p + 1)) {
            const size_t from = ++p;
            while (digit(t, p))
                p++;
            parts.push_back(t.substr(from, p - from));
            thousands = thousands && p - from == 3;
        }
        const bool date = lang != 'e' && parts.size() == 3 && parts[2].size() != 1 && std::atoi(parts[1].c_str()) <= 12;
        if (parts.size() < 3 || thousands || date || in_word(t, p))
            return false;
        const char* point = lang == 'd'                  ? " Punkt "
                            : lang == 's' || lang == 'i' ? " punto "
                            : lang == 'p'                ? " ponto "
                                                         : " point ";
        out += parts[0];
        for (size_t k = 1; k < parts.size(); k++)
            out += point + parts[k];
        i = p;
        return true;
    }
    const int b = read_int(t, q, 3);
    if (b < 0 || in_word(t, q) || (q < t.size() && t[q] == mark))
        return false;
    if (mark == ':') {
        out += std::to_string(a) +
               (lang == 'd'   ? " zu "
                : lang == 'e' ? " to "
                : lang == 'f' ? " à "
                              : " a ") +
               std::to_string(b);
        i = q;
        return true;
    }
    if (mark != '/' || lang == 'd') // German: core/num2words_de.h
        return false;
    struct part {
        int a, b;
        const char *en, *fr, *es, *it, *pt;
    };
    static const part table[] = {
        {1, 2, "one half", "un demi", "medio", "mezzo", "meio"},
        {1, 3, "one third", "un tiers", "un tercio", "un terzo", "um terço"},
        {2, 3, "two thirds", "deux tiers", "dos tercios", "due terzi", "dois terços"},
        {1, 4, "one quarter", "un quart", "un cuarto", "un quarto", "um quarto"},
        {3, 4, "three quarters", "trois quarts", "tres cuartos", "tre quarti", "três quartos"}};
    for (const part& f : table)
        if (f.a == a && f.b == b) {
            out += lang == 'e' ? f.en : lang == 'f' ? f.fr : lang == 's' ? f.es : lang == 'i' ? f.it : f.pt;
            i = q;
            return true;
        }
    return false;
}

inline std::string read_figures(const std::string& t, char lang) {
    std::string out, before; // the word before the current one
    const char* percent = lang == 'e'   ? " percent"
                          : lang == 'd' ? " Prozent"
                          : lang == 'f' ? " pour cent"
                          : lang == 's' ? " por ciento"
                          : lang == 'i' ? " per cento"
                                        : " por cento";
    for (size_t i = 0; i < t.size();) {
        const bool starts = i == 0 || (!in_word(t, i - 1) &&
                                       !(digit(t, i) && std::strchr(".,:/", t[i - 1]) && i > 1 && digit(t, i - 2)));
        size_t len = 0;
        if (starts && !digit(t, i)) {
            const money* m = money_at(t, i, lang, len);
            size_t p = i + len + (m && i + len < t.size() && t[i + len] == ' ');
            if (m && !digit(t, p) && !in_word(t, i + len)) { // "3.5 Mio. €", "in €"
                const char* german = m->sign[0] == '$' ? "Dollar" : !std::strcmp(m->en, "euro") ? "Euro" : "Pfund";
                out += lang == 'd' ? german : m->many(lang);
                i += len;
                continue;
            }
            if (m && lang != 'd' && digit(t, p)) { // "$3.50", "$3.5 million"
                const number n = read_number(t, p, lang);
                const bool plain = !n.fraction || !n.cents.empty();
                const std::string many = m->many(lang);
                bool scaled = false;
                for (const char* scale : {"million", "billion", "trillion", "thousand", "hundred"})
                    if (lang == 'e' && at(t, n.end, (std::string(" ") + scale).c_str()) &&
                        !in_word(t, n.end + 1 + std::strlen(scale))) {
                        out += n.text + " " + scale + " " + many;
                        i = n.end + 1 + std::strlen(scale);
                        scaled = true;
                        break;
                    }
                if (scaled)
                    continue;
                if (!in_word(t, n.end)) {
                    out += plain ? money_words(*m, n, lang) : n.text + " " + many;
                    i = n.end;
                    continue;
                }
            }
            if (at(t, i, "§")) {
                const size_t sign = std::strlen("§");
                const bool two = at(t, i + sign, "§");
                p = i + (two ? 2 : 1) * sign;
                while (p < t.size() && t[p] == ' ')
                    p++;
                if (digit(t, p)) {
                    out += lang == 'd'   ? (two ? "Paragrafen " : "Paragraf ")
                           : lang == 'e' ? (two ? "sections " : "section ")
                           : lang == 'f' ? (two ? "paragraphes " : "paragraphe ")
                           : lang == 's' ? (two ? "párrafos " : "párrafo ")
                           : lang == 'i' ? (two ? "paragrafi " : "paragrafo ")
                                         : (two ? "parágrafos " : "parágrafo ");
                    i = p;
                    continue;
                }
            }
            const char* numero[] = {"n.º ", "N.º ", "nº ", "Nº ", "n° ", "N° "};
            bool found = false;
            for (const char* s : numero)
                if (lang != 'e' && lang != 'd' && at(t, i, s)) {
                    out += lang == 'f' ? "numéro " : lang == 'i' ? "numero " : "número ";
                    i += std::strlen(s);
                    found = true;
                    break;
                }
            if (found || read_roman(t, i, lang, before, out))
                continue;
        }
        if (!starts || !digit(t, i)) {
            if (starts && in_word(t, i)) {
                size_t e = i;
                while (in_word(t, e))
                    e++;
                before = t.substr(i, e - i);
                out += before;
                i = e;
            } else {
                if (t[i] != ' ')
                    before.clear();
                out += t[i++];
            }
            continue;
        }
        const std::string previous = std::move(before);
        before.clear();
        const bool in_name = i > 1 && t[i - 1] == '-' && in_word(t, i - 2); // "log-2025-12-24"
        if ((!in_name && read_date(t, i, lang, out)) || read_time(t, i, lang, previous, out) ||
            read_pair(t, i, lang, out))
            continue;
        const number n = read_number(t, i, lang);
        const size_t next = n.end + (n.end < t.size() && t[n.end] == ' ');
        if (next < t.size() && t[next] == '%') {
            out += n.text + percent;
            i = next + 1;
            continue;
        }
        const money* m = lang == 'd' || lang == 'e' ? nullptr : money_at(t, next, lang, len);
        if (m && (!n.fraction || !n.cents.empty())) {
            out += money_words(*m, n, lang);
            i = next + len;
            continue;
        }
        const unit* u = nullptr;
        for (const unit& c : units()) {
            const char* name = c.name(lang);
            const size_t after = next + std::strlen(c.symbol);
            if (!name || !at(t, next, c.symbol) || in_word(t, after) || at(t, after, "/") || at(t, after, "'"))
                continue;
            if (next > n.end || !at(t, after, "-")) // not "82m-q8"
                u = &c;
            break;
        }
        if (u) {
            const std::string noun = unit_words(*u, lang, n.one());
            out += (n.one() ? one_word(noun, lang) : n.text) + " " + noun;
            i = next + std::strlen(u->symbol);
            continue;
        }
        out += n.text;
        i = n.end;
        if (i < t.size() && t[i] >= 'A' && t[i] <= 'Z') // "5G"
            out += ' ';
    }
    return out;
}

// Symbols and quantities of a text in `lang` ("en", "de-DE" ...); other languages come back without markup only.
inline std::string read(const std::string& input, const std::string& lang) {
    std::string text;
    for (size_t i = 0; i < input.size(); i++) { // no-break spaces, as French writes before "%" and "€"
        if (at(input, i, "\xc2\xa0") || at(input, i, "\xe2\x80\xaf")) {
            i += std::strlen(at(input, i, "\xc2\xa0") ? "\xc2\xa0" : "\xe2\x80\xaf") - 1;
            text += ' ';
        } else {
            text += input[i];
        }
    }
    text = core_symbols::read(text, lang);
    const std::string l = lang.substr(0, 2);
    char c = '\0';
    for (const char* known : {"en", "de", "fr", "es", "it", "pt"})
        if (l == known)
            c = l == "es" ? 's' : known[0];
    return c ? read_figures(text, c) : text;
}

} // namespace core_quantities
