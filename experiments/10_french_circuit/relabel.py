"""Re-score exp 10 step 1 answers with a rule that separates French from other languages (exp 07's rule counts Spanish as
French, because la / que / en / se are in both). Each language has marker words that the others lack; the language with the
most markers wins; Cyrillic or CJK letters (>= 10) count as "other"; no marker = "none". "loop" = one word is >= 20% of an
answer of >= 15 words (the exp 07 broken-text rule misses short loops). Usage: python3 relabel.py which_neurons.json"""
import collections, json, re, sys
MK = {"fr": "le les des du est et dans pour qui pas sur au aux avec ce cette sont mais ou je vous nous elle une c d j qu moi mon ma où plus très être",
      "en": "the an is and of to for that which not on at with this are or you we he she it be my from can while would",
      "es": "el los las del y es por con para una mi muy pero como más yo lo uno", "it": "il gli di è per con che sono una mi della nel anche più mio",
      "de": "der die das und ist ich nicht ein eine zu mit den von für auf im", "pt": "o os do da é um uma para com não mais em meu"}
MK = {k: set(v.split()) for k, v in MK.items()}
MK = {k: {x for x in v if sum(x in u for u in MK.values()) == 1} for k, v in MK.items()}          # keep unambiguous words only
def words(t): return re.findall(r"[^\W\d_]+", t.lower())
def lang(t):
    if len(re.findall(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]", t)) >= 10: return "other"
    c = {k: sum(x in v for x in words(t)) for k, v in MK.items()}; b = max(c, key=c.get)
    return "none" if c[b] == 0 else b if b in ("fr", "en") else "other"
def loop(t):
    w = words(t); return len(w) >= 15 and collections.Counter(w).most_common(1)[0][1] / len(w) >= .2
def row(A):
    c = collections.Counter(lang(o["text"]) for o in A); n = len(A)
    h = [100 * sum(lang(o["text"]) == "fr" for o in A if o["q"] % 2 == r) / sum(o["q"] % 2 == r for o in A) for r in (0, 1)]
    return f"French {100*c['fr']/n:4.0f}% (find {h[0]:3.0f} / confirm {h[1]:3.0f})  English {100*c['en']/n:3.0f}%  other {100*c['other']/n:3.0f}%  none {100*c['none']/n:3.0f}%  loop {100*sum(loop(o['text']) for o in A)/n:3.0f}%"
if __name__ == "__main__":
    R = json.load(open(sys.argv[1])); pool = collections.OrderedDict()
    for a, v in R.items(): pool.setdefault(re.sub(r"rand\d_", "random ", a), []).extend(v["ans"])
    for a, A in pool.items(): print(f"{a:28}", row(A))
