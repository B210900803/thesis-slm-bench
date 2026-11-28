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

# Зөвхөн англи хувилбар (чанарын туршилтад: жижиг загварууд монгол асуултад орос хэлээр
# хариулах, давтах хандлагатай байсан тул). Монгол асуултуудыг утгыг нь хадгалан хөрвүүлсэн.
QUERIES_EN = {
    "general": ["What is the capital of Mongolia?", "What is photosynthesis?", "Why does the sky look blue?", "Who wrote War and Peace?", "What is investment?"],
    "code": ["Write a fibonacci function in Python", "Write a SQL query to find duplicate emails", "Write a JavaScript function that sorts an array", "Fix this Python bug: for i in range(5) print(i)", "Write a Java class for a stack"],
    "math": ["Solve the equation 2x + 5 = 17", "Find the derivative of x^3 + 2x", "If 3 apples cost 12 tugriks, how much do 7 apples cost?", "Prove that the sum of two even numbers is even", "Solve x^2 - 5x + 6 = 0"],
    "tools": ["Write an API call to get the weather in Ulaanbaatar", "Create a calendar event tomorrow at 9am via tool call", "Send an email to Bat with subject Hello using a function call", "Search flights from UB to Seoul with a tool", "Convert 100 USD to MNT using the exchange tool"],
    "docs": ["Summarize the main terms of this contract: ...", "Summarize the key points of a quarterly financial report", "Write a template for an official letter", "Extract action items from meeting notes", "Write a summary of a report"],
    "struct": ["Output a JSON with fields name, age, city for a person", "Return YAML config for a web server", "Format a string so that it matches a JSON schema", "Give a CSV of 3 products with price", "Output a valid JSON array of 5 colors"],
    "write": ["Write an essay introducing yourself", "Write a short story about a robot", "Write a thank-you letter to a partner company", "Write a product description for a smart watch", "Write a poem"],
}

# Математикийн асуулгын зөв хариу (09_judge.py автоматаар шалгана). Жагсаалтын БҮХ хэсэг хариултад байх ёстой.
MATH_REFERENCE = {
    "2x + 5 = 17 тэгшитгэлийг бод": ["6"],
    "Find the derivative of x^3 + 2x": ["3x^2", "2"],
    "Хэрвээ 3 алим 12 төгрөг бол 7 алим хэд вэ?": ["28"],
    "Solve x^2 - 5x + 6 = 0": ["2", "3"],
    "Solve the equation 2x + 5 = 17": ["6"],
    "If 3 apples cost 12 tugriks, how much do 7 apples cost?": ["28"],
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
