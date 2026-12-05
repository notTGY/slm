#!/usr/bin/env -S uv run
import os
import argparse
import importlib
from difflib import SequenceMatcher

from lib import write_readme

parser = argparse.ArgumentParser(prog="SLM experiments", description="Run SLM training")
parser.add_argument("experiment", nargs="?")
parser.add_argument("--max_steps")
parser.add_argument("--num_samples")
parser.add_argument("--batch_size")
parser.add_argument("--seq_len")
parser.add_argument("--epochs")
parser.add_argument("--base_model")

base = "ft"

if __name__ == "__main__":
    args = parser.parse_args()
    experiment = args.experiment

    matched, module, mod_mtime, mod_match_size = False, None, 0, 0
    for f in os.listdir(base):
        if f[-3:] != ".py":
            continue
        if module is None:
            module = f

        if experiment is not None:
            match = SequenceMatcher(None, f, experiment).find_longest_match(
                0, len(f), 0, len(experiment)
            )
            matched = matched or match.size != 0
            if match.size > mod_match_size:
                module, mod_match_size = f, match.size
            if matched:
                continue

        mtime = os.stat(base + "/" + f).st_mtime
        if mtime > mod_mtime:
            module, mod_mtime = f, mtime
    if module is None:
        print("No experiments found")
        exit(1)

    print(f"Selected: {module}")
    imported_module = importlib.import_module(base + "." + module[:-3])
    main = getattr(imported_module, "main")

    max_steps = None if args.max_steps is None else int(args.max_steps)
    num_samples = None if args.num_samples is None else int(args.num_samples)
    batch_size = None if args.batch_size is None else int(args.batch_size)
    seq_len = None if args.seq_len is None else int(args.seq_len)
    epochs = None if args.epochs is None else int(args.epochs)
    base_model = None if args.base_model is None else args.base_model
    kwargs = {
        k: v
        for k, v in {
            "max_steps": max_steps,
            "num_samples": num_samples,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "epochs": epochs,
            "base_model": base_model,
        }.items()
        if v is not None
    }
    hf_path = main(**kwargs)
    write_readme(hf_path, module, kwargs)
