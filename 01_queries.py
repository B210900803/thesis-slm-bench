"""Туршилтын (TEST) асуулгууд - 7 ангилал x 5.
Router-ийг эдгээр дээр СУРГАХГҮЙ. Зөвхөн үнэлгээ болон SLM-ийн эрчим хүчний хэмжилтэд ашиглана.
"""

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


def test_set(per_cat=5):
    """[(асуулга, ангилал), ...]"""
    return [(q, c) for c in CATEGORIES for q in QUERIES[c][:per_cat]]
