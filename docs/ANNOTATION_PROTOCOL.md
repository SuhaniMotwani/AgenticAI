# Annotation protocol (self-recorded set)

Purpose: reproducible labels and a reported inter-annotator agreement.

1. **Annotators:** at least 2–3 people, labelling independently, without seeing each other's labels or the intended script label.
2. **What to rate per clip (listen to the whole clip; do not read any transcript first):**
   - Arousal: -1 (very low energy) to +1 (very high energy); use a fixed scale, e.g. 5 or 7 points, then map to [-1, +1].
   - Valence: -1 (very negative) to +1 (very positive); same scale.
   - State: one of calm, stressed, angry, evasive, distressed, resigned, cooperative (or the merged set in DATA.md).
   - Distress flag: yes / no / unsure (state the definition used).
3. **Definitions and anchor examples:** [TODO: one-line definition + example clip ID per state; keep examples anonymised]
4. **Training round:** annotators rate the same 20 clips, discuss disagreements, then label independently.
5. **Agreement:** compute Krippendorff's alpha (ordinal for arousal/valence, nominal for state). Report alpha per attribute and per language. Report it even if low.
6. **Aggregation:** soft labels (mean of annotators) for arousal/valence; majority vote plus label distribution for state.
7. **Language:** Hindi clips are labelled by fluent Hindi speakers.
8. **Privacy:** annotators see only anonymised clip IDs.
