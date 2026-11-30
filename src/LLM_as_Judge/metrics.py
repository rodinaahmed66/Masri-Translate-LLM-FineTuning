from deepeval.metrics import GEval

try:
    from deepeval.test_case import SingleTurnParams as P
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as P

from configs import get_settings

GENDER = (
    "Gender: English does not mark gender but Arabic does. For English to Arabic, accept masculine or feminine "
    "forms (تعبان/تعبانة, انت/انتي) unless the source clearly sets the gender (a name, 'my wife', 'she', 'he'). "
    "Penalize a gender mismatch only when the source gives a clear cue, or when the output mixes genders for the same person. "
    "For Arabic to English, pronouns and words that state gender (هو, هي, مراتي, جوزي) must be kept correctly "
    "(he/she, wife/husband). Do NOT penalize when the gender is only shown by an adjective or verb ending that English cannot express."
)

LOANWORDS = (
    "Loanwords: Egyptian Arabic often uses English words, written in Arabic script (ميتينج, بايك لاينز, ماركت شير) "
    "or in Latin script for brands and technical terms (WhatsApp, iPhone). Accept them, and also accept a native Arabic "
    "equivalent. Do not treat loanwords as formal Arabic, as errors, or as the wrong language. "
    "Penalize only if most of the Arabic sentence is left in English."
)

STEPS = {
    "meaning": [
        "The input gives the translation direction and the source text.",
        "The expected output is ONE acceptable translation, not the only one. Compare the actual output mainly with the SOURCE, then with the expected output.",
        "If the expected output contradicts the source text, trust the source.",
        "Penalize added, missing or changed information (names, numbers, time, negation, who did what).",
        "Do NOT penalize different word choice or word order, synonyms, singular/plural variants, or differences in punctuation and spelling.",
        GENDER,
        LOANWORDS,
        "For Arabic to English, names and loanwords written in Arabic script must be translated or spelled in normal English; "
        "accept common spelling variants of names.",
        "Penalize extra explanations, repeated source text, text cut off in the middle, or output in the wrong language.",
        "Accept correct paraphrases.",
        "Scoring: 9-10 all information correct; 7-8 one minor omission or addition; "
        "4-6 one clear meaning error (number, name, negation, tense, pronoun); 0-3 several errors, wrong language or unrelated.",
    ],
    "fluency": [
        "Ignore whether the translation is faithful to the source. Judge only the grammar and naturalness of the output text "
        "in the target language of the stated direction.",
        "For Egyptian Arabic, colloquial forms (مفيش, مش, بيقول, إيه, دا/دي, عايز, دلوقتي) are correct.",
        "For Egyptian Arabic, do NOT penalize missing إعراب, diacritics or spelling variation.",
        "For Egyptian Arabic, do NOT penalize English loanwords or natural Arabic/English mixing; only penalize if the mixing makes the sentence hard to read.",
        GENDER,
        "For English, use standard natural English grammar.",
        "Penalize repeated phrases, sentences cut off in the middle, or an unwanted mix of languages.",
        "Scoring: 9-10 natural; 7-8 small awkwardness; 4-6 clear grammar problems; 0-3 hard to read.",
    ],
    "dialect": [
        "If the target is Egyptian Arabic: score whether it sounds like everyday spoken Egyptian, "
        "not formal Arabic (الفصحى) and not another dialect.",
        "Egyptian markers (عايز, مش, دلوقتي, إزاي, ده/دي, بتاع, كمان) raise the score. "
        "Formal Arabic (أريد, الآن, لماذا, لا) lowers it. Gulf or Levantine words (شلونك, هلأ, كيفك) lower it a lot.",
        LOANWORDS,
        "If the target is English: score whether Egyptian slang and idioms in the source "
        "were understood, not translated literally.",
        "Scoring: 9-10 fully Egyptian (or idioms fully understood); 6-8 mostly Egyptian with some formal words "
        "(or one idiom translated literally); 3-5 mostly formal Arabic (or several literal idioms); "
        "0-2 another dialect or not Arabic.",
    ],
    "overall": [
        "Judge overall quality: meaning, grammar and naturalness together.",
        "The expected output is one acceptable translation, not the only one: do not lower the score only because the wording differs from it. "
        "If it contradicts the source, trust the source.",
        "For Egyptian Arabic, natural means colloquial Egyptian, not formal Arabic.",
        GENDER,
        LOANWORDS,
        "Give a high score only if the output is both faithful and natural.",
        "The overall score must not be higher than the meaning allows: a serious meaning error caps it at 5, "
        "and wrong language or unrelated output caps it at 2.",
    ],
}

# Which parts of the test case each criterion can see
WITH_REFERENCE = [P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT]
NO_REFERENCE = [P.INPUT, P.ACTUAL_OUTPUT]
PARAMS = {
    "meaning": WITH_REFERENCE,
    "fluency": NO_REFERENCE,
    "dialect": NO_REFERENCE,
    "overall": WITH_REFERENCE,
}


def build_metrics(judge):
    criteria = get_settings().CRITERIA
    unknown = [c for c in criteria if c not in STEPS]
    if unknown:
        raise ValueError(f"Unknown criteria {unknown}; choose from {list(STEPS)}")
    return [
        GEval(
            name=c,
            evaluation_steps=STEPS[c],
            evaluation_params=PARAMS[c],
            model=judge,
            async_mode=False,
        )
        for c in criteria
    ]
