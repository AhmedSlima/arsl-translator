import sys

USAGE = """python -m arsl <command>
  collect     record training data with the webcam
  train       train the classifier and write the report
  live        run the live translator
  tts         pre-generate the Arabic voice files (do this once with internet)
  synthetic   fake dataset to smoke-test the pipeline (NOT for the demo)"""


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "collect":
        from .collect import main as m
        m(rest)
    elif cmd == "train":
        from .train import main as m
        m(rest)
    elif cmd == "live":
        from .live import main as m
        m(rest)
    elif cmd == "tts":
        from .tts import Speaker
        from .vocab import load_vocab
        sp = Speaker(enabled=False)
        words = [s.ar for s in load_vocab() if s.kind != "neutral"]
        n = sp.prerender(words)
        print(f"{n}/{len(words)} phrases cached in {sp.dir}" + (f" ({sp.last_error})" if sp.last_error else ""))
    elif cmd == "synthetic":
        from . import dataset
        from .synthetic import make_dataset
        from .vocab import load_vocab
        rows = make_dataset([s.id for s in load_vocab()])
        dataset.append_rows(rows, "data/synthetic.csv")
        print("wrote data/synthetic.csv; train with: python -m arsl train --data data/synthetic.csv --out models/synthetic.joblib")
    else:
        print(USAGE)
        sys.exit(1)


if __name__ == "__main__":
    main()
