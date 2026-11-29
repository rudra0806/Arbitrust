"""
Sampling experiment: run the SAMPLED local model (temperature 0.7) on one
prompt several times, bypassing the calculators, and show whether its 3
samples would have been trusted and what each one concluded.

Usage (single quotes in PowerShell if the prompt contains $):
  python scripts/debug_sampling.py 'If today is Wednesday, what day is it 12 days from now?'
  python scripts/debug_sampling.py --runs 3 'your prompt'
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gateway.ask import LocalModelSampled
from gateway.answer_matching import extract_candidate_answer, is_grounded

N_SAMPLES = 3


def short(text, n=70):
    text = " ".join(str(text).split())
    return text if len(text) <= n else "..." + text[-n:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    model = LocalModelSampled()
    trusted_runs = 0
    for run in range(1, args.runs + 1):
        replies = [model(args.prompt)["text"] for _ in range(N_SAMPLES)]
        grounded = [r for r in replies if is_grounded(args.prompt, r)]
        cands = [extract_candidate_answer(r, args.prompt) for r in grounded]
        cands = [c for c in cands if c is not None]
        # Mirrors ask()'s agreement rule at the time of writing.
        agree = len(cands) >= 2 and len(set(cands)) == 1
        trusted_runs += agree
        print(f"--- Run {run}: would_agree={agree}")
        for i, r in enumerate(replies, 1):
            print(f"   sample {i} ends: {short(r)}")
    print(f"\nSummary: {trusted_runs}/{args.runs} runs would have been trusted locally.")


if __name__ == "__main__":
    main()