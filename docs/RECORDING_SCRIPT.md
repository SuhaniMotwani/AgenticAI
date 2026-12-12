# RECORDING_SCRIPT.md: acted recording script for consented volunteers

**DRAFT for human review.** Acted scenarios only. Every person, lender and situation below is
fictional: there are no real names, banks, brands or phone numbers anywhere in this script.
Hindi text: **NEEDS NATIVE REVIEW** (marked on every line).

Before any recording, each volunteer gives informed consent using
[CONSENT_FORM_TEMPLATE.md](CONSENT_FORM_TEMPLATE.md). Labelling follows
[ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md). This file does not repeat either document.

## States

The seven states are the ones named in the official brief (and in the comment on
`target_states` in `configs/states_mapping.yaml`, which is still null until a human sets it):

`calm`, `stressed`, `angry`, `evasive`, `distressed`, `resigned`, `cooperative`

`distressed` here means **financial hardship** only (see the safety block below).

## Labels: intended, not final

The state a volunteer is asked to act is the **intended label** only. The final label also needs
independent annotation by at least two annotators who do not see the intended label (see
[ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md)). Clips are always described as **acted**.

## For the recording supervisor (read before every session)

- Volunteers **act**; they do not relive or describe real events from their own lives. If a line
  feels too close to their own situation, they skip it. No reason is needed.
- Volunteers may **stop at any time** and **skip any line**. Stopping has no consequence.
- The `distressed` scenarios are about **money pressure only** (a delayed salary, an unexpected
  expense, a closed shop). They never include self-harm, suicide, violence, abuse or health crises.
  Do not improvise beyond the written lines.
- After the `distressed` block and after the `angry` block: give a **short break** (a couple of
  minutes, water, step out of the role) and a brief **debrief** ("that was acting; how are you
  feeling now?"). Do not move on until the volunteer is ready.
- If a volunteer becomes genuinely upset, stop the session. Recording can be continued another day
  or not at all.
- Never ask for, say or record a volunteer's name, phone number or any other personal detail
  during a take.

## Recording specification

- Quiet room, the same microphone for the whole session, mouth about a hand's width from the mic.
- **Mono**, sample rate **at least 16 kHz**, WAV (PCM).
- **No processing**: turn off noise suppression, automatic gain control, compression and effects.
- Files are stored only under the git-ignored data folder (`paths.self_recorded_dir` in
  `configs/data.yaml`), never in the repository and never shared with AI tools.

## File names and metadata

File name: `<speaker>_<item>_<state>_t<take>.wav`, for example `S001_EN-03_angry_t1.wav`.

- `<speaker>`: anonymised speaker ID `S001`, `S002`, ... assigned in recording order.
- `<item>`: the stable item ID from this script. The language is part of the prefix for neutral
  sentences (`EN-..` English, `HI-..` Hindi). Role-play (`RP-...`) and promise-to-pay (`PTP-..`)
  items are English only for now; translated versions will get their own prefixes.
- `<state>`: the acted state, one of the seven names above, exactly as written.
- `<take>`: `t1`, `t2`, ... (keep every take; annotators and the team decide which to use).

Metadata table (one row per clip): `clip_id` (file name without `.wav`), `speaker_id`, `language`
(`en` / `hi`), `item_id`, `item_type` (`neutral` / `roleplay` / `ptp`), `acted_state`, `take`,
`ptp_instruction` (promise-to-pay items only; an acting instruction), `sample_rate_hz`.
Any other speaker attribute is recorded only if the consent form allows it, and is used only for
fairness analysis, never as a model input.

**No names, phone numbers or other personal information** may appear in file names or metadata.
The map from speaker ID to person is kept **offline by the team leader only** and is never given to
AI tools or put in the repository.

---

## (a) Neutral sentences (matched-text sets)

The same lines are said in **every** state. Only these sentences form matched-text sets
(identical words, different affect). They contain no emotional words, no money or debt words, no
names, places or brands, and no digits (times are spelled out).

### English

| ID | Sentence |
|---|---|
| EN-01 | The kettle is on the stove. |
| EN-02 | Please close the window before the rain comes in. |
| EN-03 | The bus usually reaches the corner at seven thirty. |
| EN-04 | I left the blue umbrella near the front door. |
| EN-05 | We will look at the schedule again on Thursday morning. |
| EN-06 | Could you switch off the fan when you leave? |
| EN-07 | My shoes have been drying on the balcony since yesterday afternoon. |
| EN-08 | She asked whether the meeting starts after lunch. |
| EN-09 | The vegetables were washed and kept in a basket. |
| EN-10 | The train was crowded, so we stood the whole way. |
| EN-11 | Turn left at the gate and walk straight ahead. |
| EN-12 | He usually reads the newspaper with a cup of tea. |

### Hindi (Devanagari, with a romanised reading aid)

The Hindi lines are close in meaning to the English ones but are not checked translations.

| ID | Devanagari | Romanised | Review |
|---|---|---|---|
| HI-01 | केतली चूल्हे पर रखी है। | ketli chulhe par rakhi hai. | NEEDS NATIVE REVIEW |
| HI-02 | बारिश से पहले खिड़की बंद कर दीजिए। | baarish se pehle khidki band kar dijiye. | NEEDS NATIVE REVIEW |
| HI-03 | बस आमतौर पर साढ़े सात बजे मोड़ पर पहुँचती है। | bas aamtaur par saadhe saat baje mod par pahunchti hai. | NEEDS NATIVE REVIEW |
| HI-04 | मैंने नीली छतरी दरवाज़े के पास छोड़ दी। | maine neeli chhatri darvaaze ke paas chhod di. | NEEDS NATIVE REVIEW |
| HI-05 | हम गुरुवार सुबह फिर से समय-सारणी देखेंगे। | hum guruvaar subah phir se samay-saarani dekhenge. | NEEDS NATIVE REVIEW |
| HI-06 | जाते समय पंखा बंद कर देना। | jaate samay pankha band kar dena. | NEEDS NATIVE REVIEW |
| HI-07 | मेरे जूते कल दोपहर से बालकनी में सूख रहे हैं। | mere joote kal dopahar se balcony mein sookh rahe hain. | NEEDS NATIVE REVIEW |
| HI-08 | उसने पूछा कि बैठक खाने के बाद शुरू होगी क्या। | usne poochha ki baithak khaane ke baad shuru hogi kya. | NEEDS NATIVE REVIEW |
| HI-09 | सब्ज़ियाँ धोकर टोकरी में रख दी गई थीं। | sabziyaan dhokar tokri mein rakh di gayi thin. | NEEDS NATIVE REVIEW |
| HI-10 | ट्रेन में भीड़ थी, इसलिए हम पूरे रास्ते खड़े रहे। | train mein bheed thi, isliye hum poore raaste khade rahe. | NEEDS NATIVE REVIEW |
| HI-11 | गेट से बाएँ मुड़िए और सीधे चलते रहिए। | gate se baayein mudiye aur seedhe chalte rahiye. | NEEDS NATIVE REVIEW |
| HI-12 | वह आमतौर पर चाय के साथ अख़बार पढ़ता है। | vah aamtaur par chai ke saath akhbaar padhta hai. | NEEDS NATIVE REVIEW |

---

## (b) Role-play scenarios (English only for now)

**Not matched text.** The wording differs between states, so role-play clips must **never** be
used as matched-text sets; only the neutral sentences in (a) are. Role-plays add natural,
call-like speech.

The supervisor reads the agent line; the volunteer answers with the borrower line (the borrower
line is the clip that is labelled). Borrower lines never name the emotion: the acting comes from
the voice. The cue card describes how to speak, not what to say.

### State: calm (RP-CLM)

Cue card: steady, medium pace; relaxed mid pitch; normal loudness; even, unhurried pauses.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-CLM-01 | Good morning, I'm calling about the instalment that was due on Monday. | Yes, I saw the reminder. I'll take care of it this evening. |
| RP-CLM-02 | Could you tell me the best time to reach you? | Weekday mornings work for me, any time before eleven. |
| RP-CLM-03 | Our records show one payment is still pending. | Right, I moved it to the new account last week. Let me check. |
| RP-CLM-04 | Would you like the statement sent by email? | Email is fine. Please use the address you already have. |
| RP-CLM-05 | Is now a good time to talk for a few minutes? | Sure, go ahead. I have some time before my next call. |
| RP-CLM-06 | We can set up automatic deductions if that helps. | That sounds sensible. What do I need to send you? |

### State: stressed (RP-STR)

Cue card: faster pace; slightly raised, tight pitch; quick breaths; rushed self-corrections.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-STR-01 | Hello, I'm calling about the overdue instalment. | Can we do this quickly? I have to leave for work in a minute. |
| RP-STR-02 | Could you tell me when you expect to pay? | I'm trying to sort it out, there are just so many things due this week. |
| RP-STR-03 | We sent three reminders last month. | I know, I know. I've been meaning to call back every single day. |
| RP-STR-04 | Can you confirm your current address? | It's the same, I think. Sorry, I'm in the middle of something here. |
| RP-STR-05 | Would a later date work better for you? | Maybe, I don't know yet. Everything keeps shifting around. |
| RP-STR-06 | We need a payment date for our records. | Give me until the end of the week, I'll manage somehow. |

### State: angry (RP-ANG)

Cue card: louder; sharp, clipped word starts; pressed or raised pitch; little pausing. Break and debrief after this block.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-ANG-01 | I'm calling about the overdue instalment. | This is the fourth call today. Why do you keep calling me? |
| RP-ANG-02 | Our records show a pending amount. | Your records are wrong. I paid that already and I have the receipt. |
| RP-ANG-03 | Could you confirm your date of birth for verification? | No. You called me, so you should know who I am. |
| RP-ANG-04 | There may be a late fee on the account. | A late fee? Nobody told me anything about a late fee. |
| RP-ANG-05 | We need to discuss a payment plan. | I explained all this last week. Does nobody there write things down? |
| RP-ANG-06 | Please hold while I transfer the call. | Don't put me on hold again. Just give me a straight answer. |

### State: evasive (RP-EVA)

Cue card: hesitant, uneven pace; vague pauses; sentences trail off and get quieter at the end.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-EVA-01 | When can we expect the payment? | Well, it depends on a few things, let me get back to you. |
| RP-EVA-02 | Is this the account holder speaking? | Who's asking? They're not really available right now. |
| RP-EVA-03 | Could you confirm a date for the instalment? | Sometime soon, probably. I'll have a better idea later. |
| RP-EVA-04 | We tried calling you several times last week. | Really? I don't think my phone showed any calls. |
| RP-EVA-05 | Can you share your current employer's details? | That keeps changing, it's a bit complicated to explain. |
| RP-EVA-06 | Would you like to set up a plan today? | Maybe another day. Can you send something in writing first? |

### State: distressed (RP-DIS)

Money pressure only. Cue card: slower; shaky or breathy voice; longer pauses; pitch may waver; quieter. Break and debrief after this block.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-DIS-01 | I'm calling about the instalment due this month. | My salary hasn't come for two months. I don't know what to do. |
| RP-DIS-02 | Could you tell me when you can pay? | We had an unexpected repair at home and everything went into that. |
| RP-DIS-03 | Is there a date that would work for you? | I've already borrowed from everyone I know. There's nothing left this month. |
| RP-DIS-04 | We can look at a smaller amount. | Even a smaller amount is hard right now. The rent is also pending. |
| RP-DIS-05 | Our team can review your situation. | My shop has been shut for weeks. I'm trying, I really am. |
| RP-DIS-06 | Would you like us to call back later? | Please, give me a little time. I'm doing everything I can. |

### State: resigned (RP-RES)

Cue card: slow; flat, low pitch; low energy; falling sentence ends; little variation.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-RES-01 | I'm calling about the overdue instalment. | Yes. I know. It doesn't really matter what I say. |
| RP-RES-02 | Could we agree on a payment date? | Put down whatever date you like. It won't change much. |
| RP-RES-03 | There is a late fee on the account now. | Fine. Add it. It's just one more thing. |
| RP-RES-04 | Would a payment plan help? | I've tried plans before. They never seem to work out. |
| RP-RES-05 | Can you confirm your address for the letter? | Send it wherever. I'll read it when it comes. |
| RP-RES-06 | Is there anything we can do to help? | Not really. I'll pay when I can, that's all. |

### State: cooperative (RP-COP)

Cue card: steady, engaged pace; moderately bright pitch; clear articulation; friendly loudness.

| ID | Agent line | Borrower line |
|---|---|---|
| RP-COP-01 | I'm calling about the overdue instalment. | Thanks for calling. Let's sort it out right now. |
| RP-COP-02 | Could you confirm a payment date? | Friday works. I'll make the transfer in the morning. |
| RP-COP-03 | We can split it into two parts if that helps. | That would help a lot. Please go ahead and set it up. |
| RP-COP-04 | Can you confirm your email for the receipt? | Yes, the one on file is correct. Send it there. |
| RP-COP-05 | Is there a better number to reach you on? | This one is best. I'll keep it switched on during the day. |
| RP-COP-06 | Would you like a reminder before the due date? | Yes please, a message two days before would be useful. |

---

## (c) Promise-to-pay lines

The **reliability instruction is an acting instruction only. It is NOT ground truth about anyone's
real intent** and must never be described as such; any analysis calls it "acted reliability".
Some lines deliberately pair confident words with an unreliable delivery (and the reverse), so the
signal has to come from the voice, not the text. Default state: `calm` unless the supervisor asks
for another; record the instruction in the `ptp_instruction` metadata column.

| ID | Line | Reliability instruction (acting only) |
|---|---|---|
| PTP-01 | I'll pay the full instalment by Friday. | Say it as if you will certainly pay. |
| PTP-02 | I'll transfer it tomorrow morning, first thing. | Say it as if you will certainly pay, and it is already planned. |
| PTP-03 | I should be able to pay by next week. | Say it as if you probably will pay. |
| PTP-04 | I'll try to pay something by the end of the month. | Say it as if you are unsure whether you can. |
| PTP-05 | Yes, yes, I'll pay next week. | Say it as if you probably will not, and want the call to end. |
| PTP-06 | Okay, I'll definitely pay it soon. | Say it as if you almost certainly will not, despite the words. |

---

## Session plan (30 minutes or less per volunteer)

A full set (24 neutral sentences x 7 states + 42 role-plays + 6 promise lines) is far too long for
one person. Each volunteer records **one group** of four states; `calm` is in both groups as the
reference. Alternate groups between volunteers so every state is covered.

- Group A states: `calm`, `stressed`, `angry`, `resigned`
- Group B states: `calm`, `evasive`, `distressed`, `cooperative`

| Part | Content | Clips | Status |
|---|---|---|---|
| 1 | All 12 English neutral sentences (EN-01 to EN-12) in the group's 4 states, one take each | 48 | **Mandatory** (matched-text sets) |
| 2 | 2 role-plays per state for all 7 states (borrower lines) | 14 | Optional (recommended) |
| 3 | The 6 promise-to-pay lines | 6 | Optional (only if time remains) |
| 4 | Hindi neutral sentences (HI-01 to HI-12) in the same 4 states, after native review | 48 | Optional, Hindi speakers only, as a **separate** session |

Parts 1 to 3 = **68 clips** in one session (62 without the promise lines). Rough planning
estimate, not a measurement: about 15 s per neutral clip including the occasional retake, about
30 s per role-play, about one minute to switch state with the cue card, plus the breaks after the
`angry` and `distressed` blocks: roughly 26 to 29 minutes. Time the first sessions and drop part 3
(then part 2) if a session runs over 30 minutes. Retakes get a new take number.

Suggested order: calm first (reference), the other neutral states next, role-plays after that with
`angry` and `distressed` each followed by a break and debrief, and the promise lines last in a calm
voice.
