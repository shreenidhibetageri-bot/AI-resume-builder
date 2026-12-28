from analyzer import analyze


def test_same_text_scores_100():
    assert analyze("Python and Docker", "Python and Docker")["score"] == 100


def test_keywords_are_split_into_matched_and_missing():
    result = analyze("Python developer", "Python developer with Docker")
    assert result["matched"] == ["developer", "python"]
    assert result["missing"] == ["docker"]


def test_symbols_in_skill_names_are_kept():
    result = analyze("C++, Node.js.", "c++ c# node.js python/java")
    assert set(result["matched"]) == {"c++", "node.js"}
    assert set(result["missing"]) == {"c#", "python", "java"}


def test_text_without_real_words_does_not_crash():
    assert analyze("the and", "!!!") == {"score": 0.0, "matched": [], "missing": []}
