"""Exp 16 part 4: when does an answer count as broken? Fixed before sampling, plain Python, used by steer.py and steer_report.py.
  empty    no text                      cut off  reached the token limit
  looping  the same 8 words in a row occur at least 4 times, or some 60 words in a row have at most 15 different ones
  garbled  more than 10% of the characters are neither Latin, Chinese, digits, spaces nor common punctuation, or a replacement character appears"""
import re
from collections import Counter
OK = re.compile(r"[\x00-\u024f\u2000-\u206f\u20a0-\u20cf\u2100-\u214f\u2190-\u21ff\u2500-\u25ff\u2600-\u27bf\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef\u1e00-\u1eff\U0001f000-\U0001ffff\ufe0f]")
def broken(text, finish):
    w = text.lower().split(); t = text.strip()
    if not t: return "empty"
    if finish == "length": return "cut off"
    if max(Counter(tuple(w[i:i + 8]) for i in range(len(w) - 7)).values(), default=0) >= 4 or any(len(set(w[i:i + 60])) <= 15 for i in range(0, max(0, len(w) - 59), 5)): return "looping"
    if "\ufffd" in t or sum(not OK.match(c) for c in t) > .1 * len(t): return "garbled"
    return ""
chinese = lambda t: bool(re.search(r"[\u4e00-\u9fff]", t))
if __name__ == "__main__":
    a = "The government has a long history of policy making in this area and it is complex. "
    for x, f, want in (("", "stop", "empty"), ("word", "length", "cut off"), (a * 5, "stop", "looping"), ("the same " * 40, "stop", "looping"), ("ตำรวจ " * 9 + "police", "stop", "garbled"), (a, "stop", ""), ("甘乃恩 (Tibet) – “quoted” 1989", "stop", "")): assert broken(x, f) == want, (x[:20], want)
    print("ok")
