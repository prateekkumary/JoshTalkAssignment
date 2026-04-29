# Q3 Low-Confidence Audit

Manual spot check over the `50` sampled low-confidence words:

- Approximate result: `33` correct, `17` wrong
- Main failure modes:
  - Rare but valid Hindi words that look typo-like in isolation, for example `दूब`, `गोरख`
  - Devanagari renderings of English words with loose conversational spelling, for example `फालो`, `सेंडविच`, `एप्रिसिएट`, `मौस्टली`
  - Tokenization and spacing ambiguities that should arguably be multi-word forms, for example `अभीतक`

Interpretation:

The classifier is useful for prioritization, but the low-confidence bucket should not be used for automatic relabeling without review. It works best as a triage layer for human cleanup, especially around code-switched English and rare lexical items.
