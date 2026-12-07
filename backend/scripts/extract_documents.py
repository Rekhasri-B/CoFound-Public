from pathlib import Path
import pymupdf
import pandas as pd
import csv
import re

# Project directories
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

PDF_DIR = RAW_DIR / "pdf"
EXCEL_DIR = RAW_DIR / "excel"
TEXT_DIR = RAW_DIR / "texts"

TEXT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path):
    text = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            text.append(page.get_text())

    return "\n".join(text)


def extract_excel(path):
    sheets = pd.read_excel(path, sheet_name=None)
    text = []

    for sheet_name, dataframe in sheets.items():
        text.append(f"\nSheet: {sheet_name}\n")
        text.append(dataframe.fillna("").to_string(index=False))

    return "\n".join(text)


def main():
    sources = []
    success = 0
    failed = 0

    files = []

    if PDF_DIR.exists():
        files.extend(PDF_DIR.glob("*.pdf"))

    if EXCEL_DIR.exists():
        files.extend(EXCEL_DIR.glob("*.xlsx"))
        files.extend(EXCEL_DIR.glob("*.xls"))

    for path in files:
        try:
            if path.suffix.lower() == ".pdf":
                extracted = extract_pdf(path)
            else:
                extracted = extract_excel(path)

            extracted = clean_text(extracted)

            if not extracted:
                print(f"WARNING: No text extracted from {path.name}")
                continue

            output_name = path.stem + ".txt"
            output_path = TEXT_DIR / output_name
            output_path.write_text(extracted, encoding="utf-8")

            sources.append(
                {
                    "filename": output_name,
                    "title": path.stem.replace("_", " "),
                    "url": "",
                    "tier": "official",
                    "year": "",
                }
            )

            print(f"Extracted: {path.name}")
            success += 1

        except Exception as error:
            print(f"FAILED: {path.name} - {error}")
            failed += 1

    csv_path = RAW_DIR / "sources.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=["filename", "title", "url", "tier", "year"]
        )
        writer.writeheader()
        writer.writerows(sources)

    print("\nExtraction complete!")
    print(f"Successful: {success}")
    print(f"Failed: {failed}")
    print(f"Text files saved in: {TEXT_DIR}")
    print(f"Source catalogue saved in: {csv_path}")


if __name__ == "__main__":
    main()
