"""Подготовка исходных текстов (без разбиения на куски). Только стандартная библиотека.

Запускается из корня проекта. Повторный запуск использует скачанные исходники.
"""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BOOK_REVISION = "4df1445987d3b6f9824d508863a1a2f0a503e888"
SKLEARN_REVISION = "d42ef1273969e650154eeb0239fe51b740c35e87"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = Request(url, headers={"User-Agent": "rag-project/1.0"})
        with urlopen(request, timeout=45) as response:
            body = response.read()
        path.write_bytes(body)
    return path.read_text(encoding="utf-8")


class ArticleText(HTMLParser):
    """Только статья документации: без меню, скриптов и элементов управления."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.parts = []
        self.found = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        parent_active, parent_skip = self.stack[-1][1:] if self.stack else (False, False)
        active = parent_active or tag == "article"
        skip = parent_skip or tag in {"script", "style", "nav", "button", "svg"} or "headerlink" in attrs.get("class", "").split()
        if active and not skip:
            self.found = True
            if tag in {"p", "div", "section", "li", "h1", "h2", "h3", "h4", "pre", "tr", "br"}:
                self.parts.append("\n")
            elif tag in {"td", "th"}:
                self.parts.append(" | ")
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            self.stack.append((tag, active, skip))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                if self.stack[i][1] and not self.stack[i][2]:
                    self.parts.append("\n" if tag in {"p", "div", "section", "li", "pre", "tr", "h1", "h2", "h3", "h4"} else "")
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.stack and self.stack[-1][1] and not self.stack[-1][2]:
            self.parts.append(data)

    def text(self):
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)


def lesson_text(lesson):
    parts = [lesson["topic"], lesson.get("goal", "")]
    for section in lesson.get("sections", []):
        parts.append(section.get("title", ""))
        for block in section.get("blocks", []):
            kind = block["t"]
            if kind == "check":
                continue  # Вопросы и ответы оставляем для будущей оценки.
            if kind not in {"p", "list", "note", "table", "example", "formula", "code"}:
                raise ValueError(f"Неизвестный блок Daybook: {kind}")
            parts.append(block.get("title", ""))
            if kind == "table":
                parts.append(" | ".join(map(str, block.get("head", []))))
                parts.extend(" | ".join(map(str, row)) for row in block.get("rows", []))
            elif kind == "list":
                parts.extend(map(str, block.get("items", [])))
            elif kind == "example":
                parts.extend(map(str, block.get("steps", [])))
                parts.append(block.get("text", ""))
            else:
                parts.append(block.get("text") or block.get("tex", ""))
                parts.append(block.get("caption", ""))
    parts.extend(lesson.get("summary", []))
    return "\n\n".join(p.strip() for p in parts if p.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daybook-backup", type=Path, required=True, help="Папка датированной копии Daybook, содержащая ml/")
    args = parser.parse_args()
    backup = args.daybook_backup.resolve()
    lesson_files = sorted((backup / "ml").glob("*.json"))
    if not lesson_files:
        raise ValueError(f"Нет уроков в {backup / 'ml'}")
    documents = []

    def add(doc_id, title, language, source, source_url, text, raw_path, **extra):
        if len(text.split()) < 50:
            raise ValueError(f"Слишком мало текста: {doc_id}")
        documents.append(dict(id=doc_id, title=title, language=language, source=source,
                              source_url=source_url, text=text,
                              raw_path=raw_path.relative_to(ROOT).as_posix(),
                              raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                              **extra))

    for original in lesson_files:
        local = RAW / "daybook" / backup.name / original.name
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            shutil.copy2(original, local)
        lesson = json.loads(local.read_text(encoding="utf-8"))
        add(f"daybook-{original.stem}", lesson["topic"], "ru", "daybook", None,
            lesson_text(lesson), local, snapshot_date=backup.name,
            source_locator=f"daybook:ml/{original.stem}", license="private study material")

    book_repo = "matheusfacure/python-causality-handbook"
    book_base = f"https://raw.githubusercontent.com/{book_repo}/{BOOK_REVISION}/"
    book_license = RAW / "book/LICENSE"
    download(book_base + "LICENSE", book_license)
    for chapter in ["01-Introduction-To-Causality", "04-Graphical-Causal-Models"]:
        relative = f"causal-inference-for-the-brave-and-true/{chapter}.ipynb"
        local = RAW / "book" / (chapter + ".ipynb")
        notebook = json.loads(download(book_base + relative, local))
        # Только текстовые ячейки: без кода, выводов, рисунков и обучающих таблиц.
        texts = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
        text = "\n\n".join(texts)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"<img\b[^>]*>", "", text)
        add("book-" + chapter[:2], texts[0].strip().splitlines()[0].lstrip("# "), "en", "causal-book",
            f"https://github.com/{book_repo}/blob/{BOOK_REVISION}/{relative}", text.strip(), local,
            upstream_revision=BOOK_REVISION, license="MIT")

    sklearn_license = RAW / "sklearn/COPYING"
    download(f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{SKLEARN_REVISION}/COPYING", sklearn_license)
    for page, title in [("cross_validation", "Cross-validation: evaluating estimator performance"),
                        ("preprocessing", "Preprocessing data")]:
        url = f"https://scikit-learn.org/stable/modules/{page}.html"
        local = RAW / "sklearn" / (page + ".html")
        html = download(url, local)
        article = ArticleText()
        article.feed(html)
        if not article.found:
            raise ValueError(f"Не найдена статья: {url}")
        add("sklearn-" + page, title, "en", "scikit-learn", url, article.text(), local,
            license="BSD-3-Clause", snapshot_note="HTML stable на дату скачивания; точная копия и SHA-256 сохранены")

    output = ROOT / "data/prepared/documents.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in documents), encoding="utf-8")
    licenses = ROOT / "data/licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(book_license, licenses / "causal-book-MIT.txt")
    shutil.copyfile(sklearn_license, licenses / "scikit-learn-BSD-3-Clause.txt")
    manifest = dict(prepared_at_utc=datetime.now(timezone.utc).isoformat(), daybook_snapshot=backup.name,
                    document_count=len(documents), documents_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    documents=[{k: v for k, v in d.items() if k != "text"} | {"word_count": len(d["text"].split())} for d in documents])
    write_json(ROOT / "data/prepared/manifest.json", manifest)
    print(f"Подготовлено {len(documents)} документов; ru={sum(d['language']=='ru' for d in documents)}, en={sum(d['language']=='en' for d in documents)}")
    print(f"Слов: {sum(len(d['text'].split()) for d in documents)}. Файл: {output}")


if __name__ == "__main__":
    main()
