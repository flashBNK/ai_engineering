from pathlib import Path

def text_normalize(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = text.replace("\u00ad", "")
    for dash in "‐‑‒–—―":
        text = text.replace(dash, "-")

    for coil in "«»„“”‟":
        text = text.replace(coil, '"')

    for coil in "‘’‚‛‹›":
        text = text.replace(coil, "'")

    empty_line = 0
    lines = []
    for line in text.splitlines():
        line = " ".join(line.split())

        if line:
            empty_line = 0
        else:
            empty_line += 1
            if empty_line >= 1:
                continue

        lines.append(line)

    return "\n".join(lines)

def load_text(path: Path) -> str:
    raw = path.read_text("utf-8")
    if not raw.strip():
        raise ValueError(f"Пустой файл источника:{path}")
    return text_normalize(raw)