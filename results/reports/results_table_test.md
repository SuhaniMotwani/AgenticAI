# Results, TEST split (run once; copied verbatim from outputs/a2/eval_test.txt)

MARKDOWN (paste into docs/RESULTS_TABLE.md by hand; this tool does not write docs/)
PROVISIONAL: acted speech, few speakers, clip level. Partition: TEST (run once). Pooled CREMA-D + RAVDESS, per clip, each condition on its own usable clips, 95% speaker-bootstrap CIs. Distress: proxy labels, ONE threshold per model from clean validation at 5% FA, no smoothing.

| Model | Condition | UAR (4 states) | Macro-F1 | CCC arousal | CCC valence | Distress recall | FA achieved | Distress AUROC |
|---|---|---|---|---|---|---|---|---|
| B0 majority class | clean | 0.250 [0.250-0.250] | 0.105 [0.102-0.110] | n/a | n/a | n/a | n/a | n/a |
| B1 eGeMAPS + LR (clean training) | clean | 0.658 [0.593-0.725] | 0.658 [0.591-0.725] | n/a | n/a | n/a | n/a | n/a |
| B1b eGeMAPS + LR (telephony-augmented training) | clean | 0.607 [0.545-0.670] | 0.610 [0.548-0.671] | n/a | n/a | n/a | n/a | n/a |
| ablation: Branch A (WavLM) only | clean | 0.827 [0.779-0.877] | 0.827 [0.779-0.875] | 0.657 [0.599-0.713] | 0.385 [0.325-0.438] | 0.867 [0.778-0.935] | 0.128 [0.076-0.187] | 0.940 [0.913-0.965] |
| ablation: no contrastive loss | clean | 0.796 [0.736-0.854] | 0.798 [0.738-0.853] | 0.668 [0.602-0.732] | 0.375 [0.306-0.434] | 0.852 [0.749-0.937] | 0.116 [0.061-0.177] | 0.940 [0.913-0.966] |
| ablation: Branch B only | clean | 0.620 [0.557-0.680] | 0.617 [0.551-0.679] | 0.585 [0.532-0.645] | 0.202 [0.135-0.268] | 0.580 [0.431-0.716] | 0.123 [0.072-0.173] | 0.834 [0.792-0.884] |
| ablation: no adversaries | clean | 0.808 [0.747-0.865] | 0.808 [0.747-0.864] | 0.668 [0.601-0.731] | 0.386 [0.317-0.445] | 0.849 [0.749-0.933] | 0.102 [0.052-0.160] | 0.941 [0.913-0.967] |
| main (run1b) | clean | 0.805 [0.749-0.861] | 0.806 [0.752-0.861] | 0.664 [0.597-0.726] | 0.375 [0.307-0.436] | 0.854 [0.751-0.940] | 0.118 [0.065-0.176] | 0.941 [0.913-0.967] |
| B0 majority class | telephony | 0.250 [0.250-0.250] | 0.101 [0.092-0.112] | n/a | n/a | n/a | n/a | n/a |
| B1 eGeMAPS + LR (clean training) | telephony | 0.422 [0.367-0.484] | 0.343 [0.266-0.414] | n/a | n/a | n/a | n/a | n/a |
| B1b eGeMAPS + LR (telephony-augmented training) | telephony | 0.549 [0.474-0.627] | 0.541 [0.472-0.607] | n/a | n/a | n/a | n/a | n/a |
| ablation: Branch A (WavLM) only | telephony | 0.710 [0.640-0.788] | 0.714 [0.637-0.783] | 0.638 [0.573-0.706] | 0.244 [0.202-0.283] | 0.635 [0.496-0.791] | 0.125 [0.079-0.172] | 0.863 [0.828-0.906] |
| ablation: no contrastive loss | telephony | 0.702 [0.625-0.785] | 0.704 [0.625-0.772] | 0.643 [0.564-0.725] | 0.205 [0.171-0.238] | 0.616 [0.478-0.770] | 0.108 [0.063-0.163] | 0.865 [0.825-0.912] |
| ablation: Branch B only | telephony | 0.551 [0.459-0.655] | 0.550 [0.458-0.638] | 0.588 [0.525-0.654] | 0.107 [0.054-0.163] | 0.260 [0.145-0.396] | 0.045 [0.013-0.080] | 0.736 [0.681-0.812] |
| ablation: no adversaries | telephony | 0.703 [0.624-0.789] | 0.705 [0.627-0.775] | 0.646 [0.567-0.728] | 0.214 [0.180-0.246] | 0.626 [0.489-0.784] | 0.108 [0.063-0.163] | 0.867 [0.828-0.914] |
| main (run1b) | telephony | 0.715 [0.641-0.795] | 0.714 [0.642-0.782] | 0.648 [0.578-0.722] | 0.232 [0.196-0.265] | 0.648 [0.517-0.802] | 0.115 [0.070-0.169] | 0.871 [0.834-0.918] |
| seed 43 | - | not attempted | | | | | | |
| seed 44 | - | not attempted | | | | | | |
| cross-corpus test | - | not attempted | | | | | | |
| self-recorded set | - | not attempted | | | | | | |
| real calls | - | not attempted | | | | | | |

WHAT THESE NUMBERS DO NOT SHOW
Acted speech from two corpora (CREMA-D, RAVDESS), few speakers, short isolated clips: not real collection calls, not spontaneous speech, not Indian English or Hindi. State labels are mapped from acted emotion categories, arousal/valence are DERIVED from those categories, and distress is a PROXY label, so 'recall' means agreement with a proxy, not detection of real distress. Telephony is simulated (G.711, band-limit, synthetic noise), not a real phone line. Clip-level numbers say nothing about a live call, where the engine uses smoothing, a caller baseline and the safety FSM. With few speakers per corpus the intervals are wide; RAVDESS rows rest on very few speakers. One training seed only.
