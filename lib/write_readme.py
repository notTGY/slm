from pathlib import Path

def write_readme(hf_path, exp_name, kwargs):
    readme_path = Path(hf_path) / "README.md"
    with open(readme_path, "w") as f:
        f.write(f"# {exp_name}\n\n")
        f.write(", ".join(f"{k}={v!r}" for k, v in kwargs.items()))
