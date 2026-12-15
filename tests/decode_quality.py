"""Deterministic decode-quality suite for QALT full-model DeepSeek-1214 (temp 0)."""
import json
import re


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def _json(s):
    try:
        return json.loads(s.strip())
    except json.JSONDecodeError:
        return None


def _int(s):
    m = re.fullmatch(r"-?\d+", s)
    return int(m.group()) if m else None


CASES = [
    ("json_flat_en", 'A box has 4 red and 5 blue balls. Output exactly one JSON object with keys "red", "blue", "total" where total is their sum. No other text.', 64),
    ("json_nested_en", 'Seoul City Hall is at lat 37.5665, lon 126.978. Output exactly one JSON object with key "city" (value Seoul) and key "geo" holding an object with lat/lon numbers. No other text.', 64),
    ("kr_date", "다음 문장에서 결승골 날짜(YYYY-MM-DD 형식)만 출력하세요. 다른 텍스트 없이. 문장: 김지훈 선수는 2024년 11월 3일 대전 경기에서 결승골을 넣었다.", 32),
    ("kr_json", '다음 정보를 키 "이름", "나이", "도시"를 가진 JSON 객체 하나로 출력하세요. 다른 텍스트 없이. 정보: 이름은 박서연, 나이는 29세, 도시는 부산.', 64),
    ("math_arith", "Compute 347 * 26 + 119. Output only the integer, no commas or units.", 32),
    ("math_trip", "A train goes 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. Total distance in km? Output only the integer.", 32),
    ("str_words", 'Reverse each word in "busan metro map" keeping word order and spaces. Output only the result.', 32),
    ("py_list", "What is printed by print([x*x for x in range(5) if x % 2 == 0])? Output only the list literal.", 32),
    ("py_slice", 'What is printed by print("abcdef"[1:5].upper())? Output only the value.', 32),
    ("sql_where", "Table t(a INT): rows 10, 20, NULL, 30. Query: SELECT COUNT(*) FROM t WHERE a > 15. Output only the integer.", 32),
    ("sql_null", "Table t(a INT): rows 10, 20, NULL, 30. Query: SELECT COUNT(a) FROM t. Output only the integer.", 32),
    ("logic_syllog", 'Premises: all Zorks are Blips; some Blips fly. Conclusion: some Zorks fly. Output only "VALID" or "INVALID".', 32),
]


def check(name, answer):
    a = answer.strip()
    if name == "json_flat_en":
        return _json(a) == {"red": 4, "blue": 5, "total": 9}
    if name == "json_nested_en":
        return _json(a) == {"city": "Seoul", "geo": {"lat": 37.5665, "lon": 126.978}}
    if name == "kr_date":
        return a.strip() == "2024-11-03"
    if name == "kr_json":
        return _json(a) == {"이름": "박서연", "나이": 29, "도시": "부산"}
    if name == "math_arith":
        return _int(a) == 9141
    if name == "math_trip":
        return _int(a) == 270
    if name == "str_words":
        return _norm(a) == "nasub ortem pam"
    if name == "py_list":
        return _norm(a).replace(" ", "") == "[0,4,16]"
    if name == "py_slice":
        return a.strip() == "BCDE"
    if name == "sql_where":
        return _int(a) == 2
    if name == "sql_null":
        return _int(a) == 3
    if name == "logic_syllog":
        return _norm(a) == "invalid"
    if name == "long_retrieval":
        d = _json(a)
        return isinstance(d, dict) and d.get("alpha") == "COBALT-7741" and d.get("beta") == "HANRIVER-309" and d.get("gamma") == "SPARK-9920"
    return False


def long_case():
    facts = {15: "registry alpha code COBALT-7741 sealed at LINE-0015.", 140: "registry beta code HANRIVER-309 sealed at LINE-0140.", 252: "registry gamma code SPARK-9920 sealed at LINE-0252."}
    lines = []
    for i in range(260):
        tag = "LINE-%04d" % i
        if i in facts:
            lines.append(tag + " " + facts[i] + " 보관 기록 확인됨.")
        elif i % 2 == 0:
            lines.append(tag + " filler log entry number %d: harbor inventory reviewed, no incident, routine patrol note." % i)
        else:
            lines.append(tag + " 채움 기록 항목 %d: 항만 재고 점검 완료, 특이사항 없음, 순찰 일지 보관." % i)
    passage = "\n".join(lines)
    prompt = ("Read the passage and output exactly one JSON object with keys alpha, beta, gamma holding the three registry codes in order. No other text.\n" + passage + "\nReport alpha (early), beta (middle), gamma (near end).")
    return ("long_retrieval", prompt, 128)


if __name__ == "__main__":
    good = {"json_flat_en": '{"red": 4, "blue": 5, "total": 9}', "json_nested_en": '{"city": "Seoul", "geo": {"lat": 37.5665, "lon": 126.978}}', "kr_date": "2024-11-03", "kr_json": '{"이름": "박서연", "나이": 29, "도시": "부산"}', "math_arith": "9141", "math_trip": "270", "str_words": "nasub ortem pam", "py_list": "[0, 4, 16]", "py_slice": "BCDE", "sql_where": "2", "sql_null": "3", "logic_syllog": "INVALID", "long_retrieval": '{"alpha": "COBALT-7741", "beta": "HANRIVER-309", "gamma": "SPARK-9920"}'}
    bad = {"json_flat_en": '{"red": 4, "blue": 5}', "json_nested_en": '{"city": "Seoul", "lat": 37.5665}', "kr_date": "2024년 11월 3일", "kr_json": "박서연, 29, 부산", "math_arith": "9140", "math_trip": "271", "str_words": "busan metro map", "py_list": "[0, 1, 4]", "py_slice": "bcde ", "sql_where": "3", "sql_null": "4", "logic_syllog": "VALID", "long_retrieval": '{"alpha": "COBALT-7741", "beta": "HANRIVER-309"}'}
    for k, g in good.items():
        assert check(k, g), k
        assert not check(k, bad[k]), k + ":bad-accepted"
        assert not check(k, ""), k + ":empty-accepted"
    assert not check("no_such_case", "x")
    print("self-test ok:", len(good))
