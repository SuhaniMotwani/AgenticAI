# ASSUMPTIONS.md — assumptions and declared tools

Official rule: where something is unspecified, make a reasonable assumption and state it in the report. Log each assumption here the moment it is made; the report copies from this file.

## 1. Assumptions
| # | Date | Assumption | Why it was needed | Effect on results/claims |
|---|---|---|---|---|
| A1 | | Public emotional-speech corpora (acted) stand in for real collection calls | No real data allowed or provided | Real-call performance unvalidated |
| A2 | | Arousal/valence for category-only corpora are derived from a documented mapping | IEMOCAP/MSP-Podcast not available in time | A/V CCC on those corpora is "derived" |
| A3 | | "Distress" is defined from proxies and role-played hardship calls | No public distress ground truth | Distress metrics are "proxy" |
| A4 | | Telephony is simulated (8 kHz, 300–3,400 Hz, codec, noise) | No real telephony audio | Real lines may differ |
| A5 | | PTP outcomes (stretch) are simulated | No real payment outcomes | Stretch result is indicative only |
| A6 | | Borrower and agent are on separate channels in demo calls | Diarisation out of scope | Mono calls not supported unless stated |
| A7 | | [add more] | | |

## 2. Declared tools (paid, closed, or AI-assisted)
| Tool | Used for | In the core solution at inference? |
|---|---|---|
| Antigravity + underlying AI model(s) | Writing/reviewing code and docs during development | No |
| [add any other paid/closed API, e.g. for data generation] | | No |

Open-source components used (cite in the report): WavLM, openSMILE/eGeMAPS, Whisper (offline only), WORLD/pyworld, ONNX Runtime, Hypothesis, etc.
