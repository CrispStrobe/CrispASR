# Build per-language normalizer corpora: Rust unit-test inputs (curated) + randomized fuzz. Oracle = pokka._native.
import json, random, re, sys
from pathlib import Path
import pokka._native as n
SNAP = sys.argv[2] if len(sys.argv) > 2 else "bgub-pokka-snapshot"
SRC = Path(sys.argv[3]) / "rust/pokka-core/src/normalizer" if len(sys.argv) > 3 else Path("upstream/rust/pokka-core/src/normalizer")
OUT = Path(sys.argv[1])
fe = n.Frontend(SNAP + "/frontend")
LANGS = ["fr", "es", "pt", "de", "cs", "zh", "yue"]
FILE = {"fr": "fr.rs", "es": "es.rs", "pt": "pt.rs", "de": "de.rs", "cs": "cs.rs", "zh": "zh.rs", "yue": "zh.rs"}
lit = re.compile(r'"((?:[^"\\]|\\.)*)"')
def unesc(s):
    try:
        return json.loads('"' + s + '"')
    except Exception:
        return None
FILL = {"fr": ["Il a payé", "Le", "environ", "à", "pour", "le rendez-vous est"], "es": ["Pagó", "El", "unos", "a las", "por", "la cita es"],
        "pt": ["Pagou", "O", "cerca de", "às", "por", "a reunião é"], "de": ["Er zahlte", "Am", "etwa", "um", "für", "der Termin ist"],
        "cs": ["Zaplatil", "Dne", "asi", "v", "za", "schůzka je"], "zh": ["他付了", "在", "大约", "于", "为了", "会议是"],
        "yue": ["佢俾咗", "喺", "大約", "喺", "為咗", "會議係"]}
def rnum(r):
    k = r.random()
    if k < .3: return str(r.randint(0, 100))
    if k < .5: return str(r.randint(100, 10**7))
    if k < .6: return "-" + str(r.randint(1, 5000))
    if k < .75: return f"{r.randint(0,9999)}{r.choice([',','.'])}{r.randint(0,99):02d}"
    if k < .85: return f"{r.randint(1,999)}{r.choice(['.',' ',' '])}{r.randint(0,999):03d}"
    return str(r.randint(10**8, 10**12))
def piece(r):
    k = r.randint(0, 13)
    if k == 0: return rnum(r)
    if k == 1: return f"{r.randint(1,31)}.{r.randint(1,12)}.{r.randint(1900,2099)}"
    if k == 2: return f"{r.randint(1,31)}/{r.randint(1,12)}/{r.randint(1900,2099)}"
    if k == 3: return f"{r.randint(0,23)}:{r.randint(0,59):02d}"
    if k == 4: return rnum(r) + r.choice([" €", "€", " $", "$", " £", " Kč", " %", "%", " km", " kg", " m", " °C", " km/h", " cm", " ml", " h"])
    if k == 5: return r.choice(["€", "$", "£"]) + rnum(r)
    if k == 6: return f"{r.randint(1,100)}{r.choice(['.', 'e', 'er', 'º', 'ª', 'o', 'a', '.º'])}"
    if k == 7: return r.choice(["II", "IV", "XIV", "XX", "MCMXC", "Ludwig XIV", "Karel IV."])
    if k == 8: return str(r.randint(1000, 2099))
    if k == 9: return f"{r.randint(1,9)}/{r.randint(2,12)}"
    if k == 10: return r.choice(["z. B.", "Dr.", "M.", "Sr.", "Sra.", "etc.", "tj.", "atd.", "km²", "m³", "No.", "nº"])
    if k == 11: return f"+{r.randint(1,99)} {r.randint(100,999)} {r.randint(100,999)} {r.randint(100,999)}"
    if k == 12: return f"{r.randint(1,9)}{r.choice(['.',','])}{r.randint(1,9)} {r.choice(['Mio.','mil','millones','milhões','mld.','万','亿'])}"
    return f"{r.randint(1990,2030)}-{r.randint(1,12):02d}-{r.randint(1,28):02d}"
TESTS = "".join(q.read_text() for q in SRC.glob("*.rs"))
UPT = "".join(q.read_text() for q in (SRC.parents[3] / "tests").glob("test_*.py"))
META = set("\\^$*+?()[]{}|")
def harvest(rs):
    # short literals of the language file that look like matchable input (no regex syntax)
    out = []
    for m in lit.finditer(rs):
        t = unesc(m.group(1))
        if t and 1 <= len(t) <= 24 and not (set(t) & META) and any(ch.isalnum() or ord(ch) > 0x2000 for ch in t):
            out.append(t)
    return sorted(set(out))
for lang in LANGS:
    rs = (SRC / FILE[lang]).read_text()
    tests = rs[rs.find("#[cfg(test)]"):] if "#[cfg(test)]" in rs else ""
    cur = []
    for m in re.finditer(r'norm_lang\(\s*"' + lang + r'",\s*"((?:[^"\\]|\\.)*)"', TESTS):
        t = unesc(m.group(1))
        if t and t not in cur:
            cur.append(t)
    for m in re.finditer(r'\(\s*"' + lang + r'"\s*,\s*"((?:[^"\\]|\\.)*)"', UPT):
        t = unesc(m.group(1))
        if t and t not in cur:
            cur.append(t)
    vocab = harvest(rs)
    for m in lit.finditer(tests):
        s = unesc(m.group(1))
        if s and len(s) >= 2 and "\n" not in s and s not in cur:
            cur.append(s)
    r = random.Random(1000 + LANGS.index(lang))
    fz = []
    for w in vocab:  # every table entry next to a number, both orders
        cur.append(f"{r.choice(FILL[lang])} {rnum(r)} {w} {piece(r)}.")
        cur.append(f"{w} {rnum(r)}")
    for _ in range(2000):
        parts = [r.choice(FILL[lang])] + [r.choice(vocab) if vocab and r.random() < .35 else piece(r) for _ in range(r.randint(1, 4))]
        sep = "" if lang in ("zh", "yue") and r.random() < .5 else " "
        fz.append(sep.join(parts) + r.choice([".", "", "!", "?", "。" if lang in ("zh","yue") else "."]))
    lines = cur + fz
    exp = [fe.normalize(lang, t, None) for t in lines]
    (OUT / f"{lang}.txt").write_text("\n".join(t.replace("\\", "\\\\").replace("\n", "\\n") for t in lines) + "\n")
    (OUT / f"{lang}.expected.json").write_text(json.dumps({"curated": len(cur), "norm": exp}, ensure_ascii=False))
    print(lang, "curated", len(cur), "fuzz", len(fz))
