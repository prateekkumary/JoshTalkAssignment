# Q2 Targeted Examples

The integrated Q2 evaluation now uses a targeted validation slice that contains real cleanup opportunities from the Josh Talks data. This note remains as a supplementary stress test mined directly from Josh Talks transcripts so the behavior of the cleanup rules is visible even when raw ASR outputs do not surface every candidate clearly.

## Number Normalization: Correct Conversions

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

## Number Normalization: Edge Cases / Failure Modes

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

## English Word Detection: Tagged Examples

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
