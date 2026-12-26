# Results and limitations

As of 25 December 2026. Three full broadcasts (about 150 minutes) from an end-line camera, analyzed on an Apple M4.

## Checks

| What | Result | How it was checked |
|---|---|---|
| Naming touches, trained model | 70% | 295 hand-checked touches from one match, 5-fold cross-validation split by rally |
| Naming touches, built-in rules | 70% | the same touches |
| Dead balls, trained model | 41% | 32 examples, same split |
| Scores and point winners | the winner serves next in 188/191, 146/148 and 200/203 rallies | winner from the score, server from the overlay's underline: two separate readings |
| Rallies with a readable score | 203/203, 181/214, 255/264 | |
| Recovered ball positions | 39 of 40 right | random sample checked by eye |

The hand-checked touches start from the AI's own suggestions, and the rules were tuned while looking at some of them, so
both accuracies are probably a little flattering. They come from one match and say nothing yet about other footage.

## Limitations

- The ball is tracked in only about half of rally time, so touches are missed. This limits everything after it.
- The serve itself is found in roughly half the rallies.
- Players are tracker IDs, not jersey numbers, so one person can appear under several.
- Stats such as kills and hitting percentage follow from the detected touches and are estimates.
- Rallies are split in two when the broadcast cuts away mid-rally.
- Only an end-line camera has been tried.

Speed: about 3 minutes per minute of video, longer on battery power.
