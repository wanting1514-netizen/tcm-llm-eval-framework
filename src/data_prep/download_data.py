"""Download key data files from nihaisha-tcm repo via raw.githubusercontent.com"""
import os
import requests

BASE_URL = "https://raw.githubusercontent.com/JuneYaooo/nihaisha-tcm/main/references"
OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/data")

FILES = [
    "shanghanlun.md",
    "formula-patterns.md",
    "symptom-index.md",
    "diagnostic-logs.md",
    "clinical-cases.md",
    "bagang.md",
    "six-channel.md",
]

def download():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for fname in FILES:
        url = f"{BASE_URL}/{fname}"
        path = os.path.join(OUTPUT_DIR, fname)
        print(f"Downloading {fname}...", end=" ")
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            with open(path, "w", encoding="utf-8") as f:
                f.write(resp.text)
            print(f"OK ({len(resp.text)} chars)")
        else:
            print(f"FAILED ({resp.status_code})")

if __name__ == "__main__":
    download()
