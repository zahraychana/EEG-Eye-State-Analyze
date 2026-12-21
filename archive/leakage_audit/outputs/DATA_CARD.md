# Data card: EEG Eye State (audited release)

## Source and licence
- EEG Eye State, O. Roesler, UCI Machine Learning Repository (2013), doi:10.24432/C57G7J; re-uploaded on Kaggle (ppb00x/eeg-neuroheadset).
- Licence of the original data: CC BY 4.0. This release keeps the original values and adds annotations; cite the original dataset when using it.

## Recording
- Emotiv EPOC consumer headset, 14 channels, 128 Hz; 1 person, 1 continuous recording, 117.03 s, 14,980 rows.
- Channel values are µV with a device offset of ~4,000 µV; only the fluctuation is meaningful. Column `P` is electrode P7.

## Labels
- `eye_state`: 1 = open (8,257 rows), 2 = closed (6,723 rows); the UCI original uses 0/1. Labels were added from video.
- Evidence for the meaning: all 5 episodes shorter than 0.6 s carry label 2; blink-like events away from label changes: 6 under label 1, 0 under label 2.
- Labels come 0.16 s after the eye-movement peak (95% CI 0.12-0.38 s) and 0.27 s after its onset, on 14 clean label changes.
- 8 strong eye events have no label change (2 involve the whole head); see `events.csv`.

## Structure and quality
- 23 label changes, 24 episodes, 19 physical events after merging blinks.
- Neighbouring rows are near-copies: 82% of rows have their most similar row within 0.1 s.
- 4 device-glitch rows (`glitch_flag`, up to ~711,542 µV); 64 large but plausible single-channel deflections kept (`suspect_flag`).

## Added columns
`time_s`, `eye_state_meaning`, `episode_id`, `glitch_flag`, `suspect_flag`, `near_transition_0_5s`, `transition`, `label_delay_s` (clean label changes only), `unlabelled_event`, `cv_block_10s`.

## Known issues and recommended evaluation
- Shuffled cross-validation leaks: kNN 0.965 shuffled versus 0.511 time-blocked; always predicting 'open' gives 0.551.
- No detectable occipital alpha difference between open and closed eyes (AUC 0.50/0.50).
- Never split rows at random; group by `cv_block_10s` or `episode_id`, and report the majority rate and a chance level next to any score.
- Prefer eye-event detection (`events.csv`, ±0.5 s tolerance). Reference result on unseen time blocks: recall 0.68, precision 0.76, 2.1 false alarms per minute.

## Limitations
- One subject, one session, about two minutes: not suitable for claims of generalisation.
- The readable information is eye movement at the forehead sensors, not brain activity.
- Event times estimated from EEG are approximations; the original video is not available.
