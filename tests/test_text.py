from unittest import TestCase

from joshtalks_assignment.q3_spelling import HindiSpellingClassifier
from joshtalks_assignment.text import merge_compound_loanwords, normalize_hindi_numbers, tag_english_words


class TextUtilsTest(TestCase):
    def test_normalize_simple_number(self) -> None:
        result = normalize_hindi_numbers("तीन सौ चौवन लोग आए")
        self.assertEqual(result.normalized, "354 लोग आए")

    def test_skip_idiom(self) -> None:
        result = normalize_hindi_numbers("दो चार बातें हुईं")
        self.assertEqual(result.normalized, "दो चार बातें हुईं")

    def test_skip_loose_range(self) -> None:
        result = normalize_hindi_numbers("दो तीन लोग आए")
        self.assertEqual(result.normalized, "दो तीन लोग आए")

    def test_skip_repeated_cardinals(self) -> None:
        result = normalize_hindi_numbers("एक एक मिनट रुकिए")
        self.assertEqual(result.normalized, "एक एक मिनट रुकिए")

    def test_skip_range_before_multiplier(self) -> None:
        result = normalize_hindi_numbers("दो तीन हजार रुपये")
        self.assertEqual(result.normalized, "दो तीन हजार रुपये")

    def test_keep_valid_multiplier_number(self) -> None:
        result = normalize_hindi_numbers("एक सौ और पांच लोग आए")
        self.assertEqual(result.normalized, "105 लोग आए")

    def test_tag_english_words(self) -> None:
        tagged = tag_english_words("मेरा इंटरव्यू अच्छा गया")
        self.assertEqual(tagged, "मेरा [EN]इंटरव्यू[/EN] अच्छा गया")

    def test_tag_english_word_asr_variant(self) -> None:
        tagged = tag_english_words("दूसरा तोपिक है")
        self.assertEqual(tagged, "दूसरा [EN]तोपिक[/EN] है")

    def test_merge_compound_loanwords(self) -> None:
        merged = merge_compound_loanwords("जी फीड बैक मिलने पर सुधार करना")
        self.assertIn("फीडबैक", merged)

    def test_q3_guideline_for_roman_script(self) -> None:
        classifier = HindiSpellingClassifier({"कंप्यूटर": 5, "समस्या": 3})
        decision = classifier.classify("computer")
        self.assertEqual(decision.label, "incorrect spelling")

    def test_q3_devanagari_loanword_is_allowed(self) -> None:
        classifier = HindiSpellingClassifier({"कंप्यूटर": 5, "समस्या": 3})
        decision = classifier.classify("कंप्यूटर")
        self.assertEqual(decision.label, "correct spelling")
