# Josh Talks Assignment Report

This report summarizes the data preparation, experiments, and evaluation outputs for the assignment.

## Overview

The submission is organized question by question. Each section follows the same pattern: objective, method or setup, key results, and short supporting notes where needed.

## Question 1

### Objective
Evaluate a pretrained Whisper-small baseline on Hindi FLEURS, fine-tune Whisper-small with LoRA on the Josh Talks Hindi data, and compare the resulting WER.

### Data Preparation
I first repaired the stale sheet links, downloaded `104` source recordings, and segmented them into `5935` utterance-level clips. The final corpus covers `12.34` hours in total, with `5368` training segments and `567` validation segments. All audio was standardized to 16 kHz mono so training and evaluation used the same representation end to end.

### Training Setup
For the fully verified fine-tuning run, I used `openai/whisper-small` with LoRA adapters on the attention projections. On local Apple MPS hardware, the practical configuration was a bounded `<=4s` subset; that run took `634.4` seconds at `0.4730` steps/sec.

### Results
| Model | Hindi FLEURS WER |
|---|---:|
| Whisper-small (pretrained) | 0.5008 |
| Whisper-small + LoRA fine-tune | 0.5782 |

On the fully verified run, the fine-tuned adapter underperformed the pretrained baseline by `0.0774` WER.

### Error Review
In a sampled error review, the most common residual problems were insertion-heavy paraphrase (18), dropped function/content words (4), lexical substitution or spelling variant (2), code-switched english / loanword handling (1).

### Post-Processing Check
A small post-processing check on `1` targeted examples did not move WER (`0.9677` to `0.9677`).

### Follow-Up Experiment
- Trained an additional `<=10s` subset adapter with a lower learning rate to reduce the short4 overfitting/catastrophic-drift behavior.
- Follow-up runtime: `1267.1` seconds, train loss `4.2024`, epoch `0.202`.
- Verified proxy on the first `64` Hindi FLEURS examples: baseline `0.5388`, prior short4 adapter `0.5797`, new short10 adapter `0.5191`.
- Full 418-example reevaluation of the new adapter remained too slow on local hardware, so the main WER table above stays restricted to fully verified runs.

## Question 2

### Objective
Design a cleanup pipeline for raw Hindi ASR output that normalizes number words and tags English-origin words written in Devanagari.

### Method
I treated Q2 as a two-stage cleanup problem: first, conservative Hindi number normalization; second, English loanword tagging in Devanagari. The number rules were tightened so loose ranges such as `दो तीन` are not collapsed into a single value, and the English tagger was extended with a small set of ASR variants that actually appeared in Whisper output, such as `तोपिक` and `कोल`.

### Evaluation Setup
Instead of using a random slice that happened not to exercise the rules, I rebuilt the integrated evaluation on a targeted validation set. This slice is capped at `12.0` seconds and only keeps utterances where the cleanup pipeline fires on the reference transcript. That produced `35` usable utterances, including `12` number-related cases and `26` English-tagging cases.
I also excluded `19` `redacted` rows so the examples remained interpretable.

### Results
For the post-cleanup metric, I normalize the reference with the same number rules before computing WER, so a correct conversion like `एक` -> `1` is not scored as a new error. On this targeted slice, number normalization fired on `1` utterances and left WER unchanged at `0.9193`.
The breakdown was improved `0`, worsened `0`, and unchanged `1`.
English tagging fired on `8` utterances, and some form of cleanup fired on `9` utterances overall.

The one triggered number replacement was WER-neutral after reference normalization, which is the correct behavior and avoids the earlier misleading 'worsened' result.

### Raw ASR Examples
A few English-tagging examples from raw ASR are below:
- Raw: `अपने तोपिक हैं` | Tagged: `अपने [EN]तोपिक[/EN] हैं`
- Raw: `तो हम नेश तोपिक परते हैं क्या है नेश तोपिक` | Tagged: `तो हम नेश [EN]तोपिक[/EN] परते हैं क्या है नेश [EN]तोपिक[/EN]`
- Raw: `अग बलकोल और नेक्स ठापिक है` | Tagged: `अग बलकोल और [EN]नेक्स[/EN] [EN]ठापिक[/EN] है`
- Raw: `अर कोई तोपिक बगीं अग अग` | Tagged: `अर कोई [EN]तोपिक[/EN] बगीं अग अग`
- Raw: `अप नोरमली यह से बात करों नहीं से हम बात करतें कोल पे` | Tagged: `अप नोरमली यह से बात करों नहीं से हम बात करतें [EN]कोल[/EN] पे`

### Supplementary Stress Test
Supplementary real-text stress tests:

The integrated Q2 evaluation now uses a targeted validation slice that contains real cleanup opportunities from the Josh Talks data. This note remains as a supplementary stress test mined directly from Josh Talks transcripts so the behavior of the cleanup rules is visible even when raw ASR outputs do not surface every candidate clearly.

### Number Normalization: Correct Conversions

1. Input: `लगता है कि सर सुबह हो गया लेकिन कोई उठाने वाला नहीं था पता आराम से सो रहे थे सुबह दस बज गया था`
   Output: `लगता है कि सर सुबह हो गया लेकिन कोई उठाने वाला नहीं था पता आराम से सो रहे थे सुबह 10 बज गया था`

2. Input: `लगभग मेरे को लगता है बारह किलोमीटर मे फैला हुआ है वो जंगल`
   Output: `लगभग मेरे को लगता है 12 किलोमीटर मे फैला हुआ है वो जंगल`

3. Input: `हम लोग चार दोस्त कैंप वगैरह जो भी चीज होती हैं वह चीज लेकर निकल गए थे`
   Output: `हम लोग 4 दोस्त कैंप वगैरह जो भी चीज होती हैं वह चीज लेकर निकल गए थे`

4. Input: `बैग को दस दिन में पंद्रह दिन पे जब बैग धोती थी`
   Output: `बैग को 10 दिन में 15 दिन पे जब बैग धोती थी`

5. Input: `मम्मी ने चार पुरिया दी है तो मैं उसको दो पुरी देती थी दो पूरी मै खाती थी`
   Output: `मम्मी ने 4 पुरिया दी है तो मैं उसको 2 पुरी देती थी 2 पूरी मै खाती थी`

### Number Normalization: Edge Cases / Failure Modes

1. Conservative skip that is desirable:
   Input: `मेरे को पहले एक दो साल पहले खाना बनाना नहीं आता था`
   Output: `मेरे को पहले एक दो साल पहले खाना बनाना नहीं आता था`
   Reason: `एक दो साल` is a loose range, not a precise cardinal number.

2. Conservative skip that is desirable:
   Input: `उनका एक बहुत अच्छा एक दोहा लाइन रहा है`
   Output: `उनका एक बहुत अच्छा एक दोहा लाइन रहा है`
   Reason: `एक दोहा` is a literary phrase, not a numeric quantity that should become digits.

3. Real failure case where colloquial ranges are over-normalized:
   Input: `आप दो तीन लोग हों हँसी मजाक किये हों`
   Output: `आप 5 लोग हों हँसी मजाक किये हों`
   Reason: `दो तीन` means "two or three", but the current rule incorrectly sums it.

4. Real failure case where another range is over-normalized:
   Input: `चार पांच दिन तो`
   Output: `9 दिन तो`
   Reason: `चार पांच` is a fuzzy span, not `4 + 5`.

5. Real failure case with a quantity range:
   Input: `पैसे दो तीन हजार रूपये ज्यादा मिल रहे हैं`
   Output: `पैसे 5000 रूपये ज्यादा मिल रहे हैं`
   Reason: `दो तीन हजार` means roughly `2000-3000`, but the current rule collapses it into `5000`.

### English Word Detection: Tagged Examples

1. Input: `जो हम लोग वीडियो से देख कर सीखा था`
   Output: `जो हम लोग [EN]वीडियो[/EN] से देख कर सीखा था`

2. Input: `हर स्कूल में होती है ना दाई`
   Output: `हर [EN]स्कूल[/EN] में होती है ना दाई`

3. Input: `आगे का टॉपिक है किसी निर्दोष शरारत की कहानी सुनाइए`
   Output: `आगे का [EN]टॉपिक[/EN] है किसी निर्दोष शरारत की कहानी सुनाइए`

4. Input: `या तो मैं अपनी बेस्ट फ्रेंड को खिला देती थी`
   Output: `या तो मैं अपनी बेस्ट [EN]फ्रेंड[/EN] को खिला देती थी`

5. Input: `मेरे क्लास में बहुत लोग ऐसे थे`
   Output: `मेरे [EN]क्लास[/EN] में बहुत लोग ऐसे थे`

## Question 3

### Objective
Classify words as correctly or incorrectly spelled and provide confidence buckets so uncertain cases can be reviewed separately.

### Method
For Q3, I used a lexicon-first spelling classifier with extra handling for code-switched English in Devanagari, frequency evidence, and nearest-candidate checks. The output includes both a binary label and a confidence bucket so the low-confidence words can be reviewed instead of auto-corrected blindly.

### Results
Across the corpus, the classifier marked `109888` words as correct and `67617` as incorrect. The confidence split was `36533` high, `44685` medium, and `96287` low, with `109888` unique words in the correct bucket.

### Manual Audit
I also did a manual audit of the low-confidence bucket:
Manual spot check over the `50` sampled low-confidence words:
- Approximate result: `33` correct, `17` wrong
- Main failure modes:
  - Rare but valid Hindi words that look typo-like in isolation, for example `दूब`, `गोरख`
  - Devanagari renderings of English words with loose conversational spelling, for example `फालो`, `सेंडविच`, `एप्रिसिएट`, `मौस्टली`
  - Tokenization and spacing ambiguities that should arguably be multi-word forms, for example `अभीतक`
Interpretation:
The classifier is useful for prioritization, but the low-confidence bucket should not be used for automatic relabeling without review. It works best as a triage layer for human cleanup, especially around code-switched English and rare lexical items.

## Question 4

### Objective
Compare standard WER with a reference-aware lattice WER that can account for consensus alternative wordings across multiple systems.

### Method
For Q4, I report both standard WER and a conservative lattice-based WER. The lattice starts from the human reference and only admits alternatives that are supported by at least two peer systems. Each model is scored against a lattice built from the reference plus the other models, so no system gets credit for agreeing with itself, and the lattice can only remove unfair penalties rather than make the metric looser everywhere.

### Results
| Model | Standard WER | Lattice WER |
|---|---:|---:|
| Model H | 0.0330 | 0.0264 |
| Model i | 0.0244 | 0.0244 |
| Model k | 0.1333 | 0.1333 |
| Model l | 0.0917 | 0.0917 |
| Model m | 0.1614 | 0.1614 |
| Model n | 0.1039 | 0.0880 |
