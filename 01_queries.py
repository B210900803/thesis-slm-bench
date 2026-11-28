"""Туршилтын (TEST) асуулгууд.
  QUERIES       : бидний бичсэн 7 ангилал x 5 асуулга (SLM-ийн эрчим хүчний хэмжилтэд)
  external_test : бусад хүмүүсийн бичсэн асуулга (external_test.csv) - router-ийн бие даасан үнэлгээ
Router-ийг эдгээр дээр СУРГАХГҮЙ.
"""
import csv

CATEGORIES = ["general", "code", "math", "tools", "docs", "struct", "write"]

QUERIES = {
    "general": ["Монгол улсын нийслэл хаана вэ?", "Фотосинтез гэж юу вэ?", "Яагаад тэнгэр цэнхэр харагддаг вэ?", "Who wrote War and Peace?", "Хөрөнгө оруулалт гэж юу вэ?"],
    "code": ["Python-оор fibonacci функц бич", "Write a SQL query to find duplicate emails", "JavaScript-ээр массив эрэмбэлэх функц бич", "Fix this Python bug: for i in range(5) print(i)", "Write a Java class for a stack"],
    "math": ["2x + 5 = 17 тэгшитгэлийг бод", "Find the derivative of x^3 + 2x", "Хэрвээ 3 алим 12 төгрөг бол 7 алим хэд вэ?", "Prove that the sum of two even numbers is even", "Solve x^2 - 5x + 6 = 0"],
    "tools": ["Улаанбаатарын цаг агаарыг авах API дуудлага бич", "Create a calendar event tomorrow at 9am via tool call", "Send an email to Bat with subject Hello using a function call", "Search flights from UB to Seoul with a tool", "Convert 100 USD to MNT using the exchange tool"],
    "docs": ["Энэ гэрээний гол нөхцлүүдийг товчло: ...", "Summarize the key points of a quarterly financial report", "Албан тоотын загвар бич", "Extract action items from meeting notes", "Тайлангийн хураангуй бич"],
    "struct": ["Output a JSON with fields name, age, city for a person", "Return YAML config for a web server", "Тэмдэгт мөрийг JSON schema-д тохируулж гарга", "Give a CSV of 3 products with price", "Output a valid JSON array of 5 colors"],
    "write": ["Өөрийн танилцуулга эссэ бич", "Write a short story about a robot", "Хамтрагч компанид талархлын захидал бич", "Write a product description for a smart watch", "Шүлэг бичиж өг"],
}

# Математикийн асуулгын зөв хариу (09_judge.py автоматаар шалгана). Жагсаалтын БҮХ хэсэг хариултад байх ёстой.
MATH_REFERENCE = {
    "2x + 5 = 17 тэгшитгэлийг бод": ["6"],
    "Find the derivative of x^3 + 2x": ["3x^2", "2"],
    "Хэрвээ 3 алим 12 төгрөг бол 7 алим хэд вэ?": ["28"],
    "Solve x^2 - 5x + 6 = 0": ["2", "3"],
}

EXTERNAL_CSV = "external_test.csv"


def load_external(path=EXTERNAL_CSV):
    """external_test.csv -> [(асуулга, ангилал), ...]
    Баганууд: query,category[,author]. Ангилал нь CATEGORIES-ийн нэг байх ёстой."""
    rows, bad = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line_no, r in enumerate(csv.DictReader(f), start=2):
            q = (r.get("query") or "").strip()
            c = (r.get("category") or "").strip().lower()
            if not q:
                continue
            if c in CATEGORIES:
                rows.append((q, c))
            else:
                bad.append((line_no, c, q))
    if bad:
        print(f"АНХААР: {path}-д буруу ангилалтай {len(bad)} мөр алгасав, жишээ: {bad[:3]}")
    return rows


def test_set(per_cat=5, path=None):
    """[(асуулга, ангилал), ...]  path өгвөл тэр CSV-ээс, үгүй бол QUERIES-ээс."""
    if path:
        return load_external(path)
    return [(q, c) for c in CATEGORIES for q in QUERIES[c][:per_cat]]
