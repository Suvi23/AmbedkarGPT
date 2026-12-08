# evaluate.py

import csv
import re

from rag_engine import RagEngine


# Each test case has:
#   question          the question sent to the system
#   answerable        True if the speeches contain the answer, False if not
#   group             "hand_checked"  - expected pages were read and confirmed
#                     "phrase_search" - expected pages are every page from a keyword
#                                       search, so they are a broad list
#                     "unanswerable"  - the topic is not in the book
#   expected_pages    PDF page numbers (not printed book numbers)
#   reference_answer  a short correct answer, used when reviewing results by hand


TEST_CASES = [
    # ---- Hand-checked answerable questions ----
    {
        "question": "What did Ambedkar say about social democracy?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [237, 238],
        "reference_answer": (
            "Political democracy has little value without social democracy. "
            "Democracy is a form of society that needs respect and equality "
            "between people and no rigid social barriers."
        ),
    },
    {
        "question": "How does Ambedkar describe an ideal society?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [12],
        "reference_answer": (
            "An ideal society is mobile, has channels for passing on change, "
            "shares many interests, and has free contact between groups."
        ),
    },
    {
        "question": "What does Ambedkar say democracy really is?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [12, 237],
        "reference_answer": (
            "Democracy is not only a form of government. It is a mode of "
            "associated living and a form of society based on respect for others."
        ),
    },
    {
        "question": "What did Ranade argue about rights in Hindu society?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [238],
        "reference_answer": (
            "Ranade said Hindu society had no rights that moral sense could "
            "recognize, only privileges for a few and disabilities for many, "
            "and he worked to create rights."
        ),
    },
    {
        "question": "What was the conflict between Ranade and his opponents about?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [238],
        "reference_answer": (
            "The conflict was whether political freedom or strong moral fiber "
            "matters more for a nation. Ranade held that moral stamina matters more."
        ),
    },
    {
        "question": "What did the dvijas refuse to give the Shudras?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [100],
        "reference_answer": (
            "The dvijas did not want to give social equality to the touchable "
            "and untouchable Shudras."
        ),
    },
    {
        "question": "What is Appendix II in this book about?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [101],
        "reference_answer": (
            "Appendix II is Dr. Ambedkar's reply to the Mahatma (Gandhi)."
        ),
    },
    {
        # Known retrieval miss: page 2 holds the dates but is not retrieved.
        # Kept in the test set on purpose, so the miss shows up in the results.
        "question": "When was Dr. Ambedkar born and when did he die?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [2],
        "reference_answer": "He was born on 14 April 1891 and died on 6 December 1956.",
    },
    {
        "question": "Who compiled this volume?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [4],
        "reference_answer": "The volume was compiled by Vasant Moon.",
    },
    {
        "question": "Who published the Collected Works of Dr. Ambedkar?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [4, 6, 10],
        "reference_answer": (
            "The Dr. Ambedkar Foundation, under the Ministry of Social Justice."
        ),
    },
    {
        "question": "Which works are listed as published volumes?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [512],
        "reference_answer": (
            "The list includes Castes in India and Annihilation of Caste, among others."
        ),
    },
    {
        "question": "How did Ambedkar judge the religions or faiths of the world?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [98],
        "reference_answer": (
            "He judged faiths by a strict standard, and by that standard every "
            "known living faith would probably fail."
        ),
    },
    {
        "question": "What responsibility did Ambedkar place on the Savarnas?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [97],
        "reference_answer": (
            "Savarnas with learning and influence have a special responsibility "
            "in the matter under discussion."
        ),
    },
    {
        "question": "What does Ambedkar mean by social endosmosis?",
        "answerable": True,
        "group": "hand_checked",
        "expected_pages": [12],
        "reference_answer": (
            "Free channels of contact and communication between the parts of "
            "society, which he links to fraternity."
        ),
    },

    # ---- Answerable, broad phrase-search lists ----
    {
        "question": "What did Ambedkar say about the caste system?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            21, 22, 24, 30, 31, 32, 36, 42, 43, 46, 47, 48, 56, 57, 62, 63, 64,
            65, 66, 67, 68, 71, 72, 79, 85, 86, 87, 99, 101, 102, 106, 182, 183,
            234, 236, 265, 508, 509,
        ],
        "reference_answer": (
            "He criticized caste as a barrier to equality and social unity."
        ),
    },
    {
        "question": "What did Ambedkar say about the rights of minorities?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            14, 57, 58, 172, 180, 182, 184, 185, 267, 289, 364, 365, 379, 380,
            381, 383, 384, 387, 389, 390, 391, 393, 396, 398, 399, 400, 404, 406,
            408, 410, 412, 413, 414, 415, 416, 417, 418, 420, 422, 424, 426, 428,
            429, 430, 432, 434, 435, 436, 437, 438, 440, 442, 443, 444, 446, 448,
            450, 452, 454, 456, 458, 460, 462, 464, 512,
        ],
        "reference_answer": (
            "Minorities need constitutional safeguards rather than depending "
            "on the goodwill of the majority."
        ),
    },
    {
        "question": "What did Ambedkar say about Gandhi's views on caste?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            14, 38, 40, 83, 96, 146, 149, 173, 220, 222, 223, 224, 226, 228, 230,
            232, 234, 236, 238, 240, 241, 242, 243, 244, 246, 248, 250, 252, 254,
            361, 365, 366, 367, 437, 447, 509, 512, 513,
        ],
        "reference_answer": (
            "He disagreed with Gandhi's position on caste and untouchability."
        ),
    },
    {
        # Page 5 was removed: checked by hand, it does not discuss education.
        "question": "Why did Ambedkar consider education important?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            73, 77, 78, 94, 164, 176, 177, 230, 231, 234, 240, 248, 267, 268,
            270, 276, 280, 282, 283, 290, 355, 381, 389, 390, 398, 406, 407, 409,
            410, 416, 417, 418, 440, 445, 489, 498, 499, 509,
        ],
        "reference_answer": (
            "Education was a way for oppressed groups to gain knowledge, "
            "self-respect and the power to demand their rights."
        ),
    },
    {
        "question": "What did Ambedkar say about the Congress and the untouchables?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            53, 54, 56, 146, 147, 160, 163, 165, 170, 171, 173, 177, 181, 183,
            224, 232, 239, 240, 243, 244, 251, 252, 253, 255, 278, 288, 290, 297,
            343, 344, 345, 349, 363, 365, 373, 375, 423, 438, 459, 460, 461, 508,
            513,
        ],
        "reference_answer": (
            "He criticized the Congress for not doing enough for the untouchables."
        ),
    },
    {
        "question": "What did Ambedkar say about fundamental rights?",
        "answerable": True,
        "group": "phrase_search",
        "expected_pages": [
            135, 172, 237, 392, 398, 399, 406, 407, 410, 421, 423, 424, 425, 427,
            509,
        ],
        "reference_answer": (
            "Rights need constitutional protection, and fundamental rights "
            "safeguard the others."
        ),
    },

    # ---- Unanswerable: the speeches should not contain these ----
    {
        "question": "What did Ambedkar think about smartphones?",
        "answerable": False,
        "group": "unanswerable",
        "expected_pages": [],
        "reference_answer": "The system should say the speeches do not contain this.",
    },
    {
        "question": "What did Ambedkar say about cryptocurrency?",
        "answerable": False,
        "group": "unanswerable",
        "expected_pages": [],
        "reference_answer": "The system should say the speeches do not contain this.",
    },
    {
        "question": "Who won the 2022 FIFA World Cup?",
        "answerable": False,
        "group": "unanswerable",
        "expected_pages": [],
        "reference_answer": "The system should say the speeches do not contain this.",
    },
    {
        "question": "What did Ambedkar say about climate change?",
        "answerable": False,
        "group": "unanswerable",
        "expected_pages": [],
        "reference_answer": "The system should say the speeches do not contain this.",
    },
    {
        "question": "What is the capital of Australia?",
        "answerable": False,
        "group": "unanswerable",
        "expected_pages": [],
        "reference_answer": "The system should say the speeches do not contain this.",
    },
]


REFUSAL_PHRASES = (
    "do not contain enough information",
    "cannot find sufficient evidence",
    "not enough information to answer",
)


def is_refusal(answer):
    """Check whether the answer uses the project's refusal wording."""
    text = " ".join(answer.lower().split())
    return any(phrase in text for phrase in REFUSAL_PHRASES)


def get_cited_pages(answer):
    """Find citations written like 'Page 237'."""
    matches = re.findall(r"\bpage\s+(\d+)\b", answer, flags=re.IGNORECASE)
    return {int(page) for page in matches}


def format_pages(pages):
    """Turn a set of page numbers into text like '12, 237'."""
    return ", ".join(str(page) for page in sorted(pages)) or "None"


def evaluate_case(engine, test):
    """Run one question through the pipeline and measure the result."""
    result = engine.ask(test["question"])
    answer = result["answer"]

    source_pages = {int(doc.metadata["page"]) for doc in result["sources"]}
    cited_pages = get_cited_pages(answer)
    expected_pages = set(test["expected_pages"])

    refused = is_refusal(answer)
    answerability_correct = (not refused) == test["answerable"]

    page_hit = None
    page_recall = None
    page_precision = None
    if test["answerable"] and expected_pages:
        overlap = expected_pages & source_pages
        page_hit = bool(overlap)
        page_recall = len(overlap) / len(expected_pages)
        page_precision = len(overlap) / len(source_pages) if source_pages else 0.0

    citations_ok = None
    if test["answerable"]:
        citations_ok = bool(cited_pages) and cited_pages.issubset(source_pages)

    return {
        "question": test["question"],
        "group": test["group"],
        "answerable_expected": test["answerable"],
        "answerability_correct": answerability_correct,
        "expected_pages": format_pages(expected_pages) if expected_pages else "N/A",
        "retrieved_pages": format_pages(source_pages),
        "page_hit": page_hit,
        "page_recall": page_recall,
        "page_precision": page_precision,
        "cited_pages": format_pages(cited_pages),
        "citations_match_retrieved": citations_ok,
        "reference_answer": test["reference_answer"],
        "answer": answer,
        "faithfulness_review": "",
        "relevance_rating_1_to_5": "",
    }


def save_csv(rows, path="evaluation_results.csv"):
    """Save results to CSV. Empty values are written as N/A, floats with 2 decimals."""
    columns = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                if value is None:
                    clean[key] = "N/A"
                elif isinstance(value, float):
                    clean[key] = f"{value:.2f}"
                else:
                    clean[key] = value
            writer.writerow(clean)


def summarize(title, rows):
    """Print the main numbers for one group of questions."""
    print(f"\n--- {title} ({len(rows)} questions) ---")

    correct = sum(r["answerability_correct"] for r in rows)
    print(f"Answerability correct: {correct}/{len(rows)}")

    scored = [r for r in rows if r["page_hit"] is not None]
    if scored:
        hits = sum(r["page_hit"] for r in scored)
        avg_recall = sum(r["page_recall"] for r in scored) / len(scored)
        avg_precision = sum(r["page_precision"] for r in scored) / len(scored)
        print(f"Expected page hit: {hits}/{len(scored)} ({hits / len(scored):.0%})")
        print(f"Average expected-page recall: {avg_recall:.0%}")
        print(f"Average share of retrieved pages on expected list: {avg_precision:.0%}")

    cited = [r for r in rows if r["citations_match_retrieved"] is not None]
    if cited:
        good = sum(r["citations_match_retrieved"] for r in cited)
        print(f"Citations point to retrieved pages: {good}/{len(cited)}")


def print_failures(rows):
    """List every question that failed a check, with the reason."""
    print("\n--- Failures to review ---")
    found_any = False

    for row in rows:
        reasons = []
        if not row["answerability_correct"]:
            if row["answerable_expected"]:
                reasons.append("refused an answerable question")
            else:
                reasons.append("answered an unanswerable question")
        if row["page_hit"] is False:
            reasons.append("no expected page retrieved")
        if row["citations_match_retrieved"] is False:
            reasons.append("citation not in retrieved pages")

        if reasons:
            found_any = True
            print(f"- [{row['group']}] {row['question']}")
            print(f"    {'; '.join(reasons)}")

    if not found_any:
        print("None")


def main():
    engine = RagEngine()
    rows = []

    for number, test in enumerate(TEST_CASES, start=1):
        print(f"\n[{number}/{len(TEST_CASES)}] {test['question']}")
        row = evaluate_case(engine, test)
        rows.append(row)

        print(f"  Retrieved pages: {row['retrieved_pages']}")
        print(f"  Answerability: {'PASS' if row['answerability_correct'] else 'FAIL'}")
        print(f"  Answer: {row['answer']}")

    save_csv(rows)

    total_correct = sum(r["answerability_correct"] for r in rows)
    print(f"\n=== Overall answerability: {total_correct}/{len(rows)} "
          f"({total_correct / len(rows):.0%}) ===")

    summarize("Hand-checked pages", [r for r in rows if r["group"] == "hand_checked"])
    summarize("Phrase-search pages (broad)", [r for r in rows if r["group"] == "phrase_search"])
    summarize("Unanswerable", [r for r in rows if r["group"] == "unanswerable"])
    print_failures(rows)
    print("\nDetailed results saved to evaluation_results.csv")


if __name__ == "__main__":
    main()