"""Diagnostic: ask every DIRECT-table question and grade the greedy reply.

    python3 tests/check_answers.py [--show-all]

A reply counts as correct when it is (nearly) one of the answers the corpus pairs with
that question - we compare on normalised alphanumerics and allow a small edit distance,
because a 578k model sometimes stops a character early.
"""
import argparse, json, os, sys, difflib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_corpus
from eval import load_model, reply

def norm(s):
    return "".join(ch.lower() for ch in s if ch.isalnum() or ch == " ").strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-all", action="store_true")
    ap.add_argument("--min-score", type=float, default=0.86)
    args = ap.parse_args()
    model, tok, meta = load_model()
    questions = list(make_corpus.DIRECT.keys()) + list(make_corpus.FACTS.keys())
    rows = []
    for q in questions:
        answers = make_corpus.DIRECT.get(q) or make_corpus.FACTS[q]
        got = reply(model, tok, q)
        best = max(difflib.SequenceMatcher(None, norm(got), norm(a)).ratio() for a in answers)
        ok = best >= args.min_score
        rows.append((q, got, best, ok))
    passed = sum(1 for r in rows if r[3])
    for q, got, score, ok in rows:
        if args.show_all or not ok:
            print(f"{'ok ' if ok else 'BAD'} {score:.2f}  {q!r:40s} -> {got!r}")
    print(f"\n{passed}/{len(rows)} questions answered correctly "
          f"({100*passed/len(rows):.1f}%)")
    sys.exit(0 if passed == len(rows) else 1)

if __name__ == "__main__":
    main()
