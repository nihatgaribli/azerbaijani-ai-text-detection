# P-020 result tables

Made by src/report.py. Brackets: 95% bootstrap intervals (sites, topics and threshold re-drawn). Passages: human web 486, human matched 162, human wiki 400, human natural 345, machine all 1499, plain all 476, plain, letters left out 356.

## Machine text caught, threshold at 5% of human calibration passages (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 20.6 [9.7, 24.9] | 0.1 [0.0, 0.4] | 6.9 [4.6, 14.3] | 16.7 [7.3, 20.5] |
| Fast-DetectGPT, Qwen3-1.7B | 14.7 [9.0, 19.5] | 0.3 [0.1, 0.6] | 3.9 [1.5, 7.1] | 13.5 [7.8, 18.3] |
| Fast-DetectGPT, Llama-3.2-3B | 35.2 [27.0, 40.8] | 0.1 [0.0, 0.4] | 6.1 [4.3, 9.1] | 32.0 [23.6, 36.4] |
| Binoculars, Qwen3-1.7B pair | 12.6 [8.7, 16.2] | 0.4 [0.1, 0.7] | 5.3 [3.3, 8.1] | 11.7 [7.7, 15.5] |
| fakespot RoBERTa (English) | 2.6 [1.0, 5.4] | 2.5 [1.5, 5.0] | 5.5 [3.1, 12.8] | 2.8 [1.0, 5.4] |
| ChatGPT-detector RoBERTa (English) | 2.0 [0.8, 3.1] | 0.1 [0.0, 0.2] | 0.3 [0.0, 0.7] | 2.0 [0.7, 3.0] |
| XLM-R, trained on standard | 95.9 [93.5, 97.7] | 3.4 [1.4, 7.2] | 17.2 [14.9, 19.4] | 95.8 [93.2, 97.6] |
| XLM-R, trained on both | 95.5 [92.1, 97.2] | 95.0 [91.7, 96.7] | 95.5 [93.6, 97.0] | 95.5 [92.0, 97.2] |
| mDeBERTa, trained on standard | 97.8 [96.7, 98.8] | 88.3 [84.1, 92.9] | 95.4 [94.0, 96.7] | 97.6 [96.5, 98.7] |
| mDeBERTa, trained on both | 97.9 [96.7, 98.7] | 97.6 [96.3, 98.4] | 97.6 [96.3, 98.5] | 97.9 [96.7, 98.7] |
| Surface features | 67.2 [57.1, 81.1] | 66.8 [56.9, 80.9] | 66.8 [56.9, 81.1] | 67.5 [57.4, 81.5] |

## Human web passages flagged, 5% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 5.6 [1.7, 9.1] | 0.0 [0.0, 0.0] | 3.7 [1.2, 7.0] | 4.3 [1.2, 7.4] |
| Fast-DetectGPT, Qwen3-1.7B | 7.2 [3.8, 11.1] | 0.0 [0.0, 0.0] | 3.5 [1.3, 7.8] | 6.6 [3.6, 9.5] |
| Fast-DetectGPT, Llama-3.2-3B | 5.6 [3.1, 7.7] | 0.0 [0.0, 0.0] | 5.3 [3.2, 9.6] | 5.1 [2.3, 7.2] |
| Binoculars, Qwen3-1.7B pair | 7.4 [4.7, 10.6] | 0.0 [0.0, 0.0] | 4.9 [2.6, 7.6] | 6.2 [3.9, 9.6] |
| fakespot RoBERTa (English) | 3.1 [1.5, 5.3] | 2.7 [1.2, 4.8] | 5.1 [2.3, 8.8] | 2.9 [1.4, 5.1] |
| ChatGPT-detector RoBERTa (English) | 8.2 [4.1, 10.7] | 1.8 [0.4, 3.2] | 5.3 [1.7, 10.1] | 8.4 [3.9, 11.0] |
| XLM-R, trained on standard | 5.4 [3.4, 9.4] | 0.0 [0.0, 0.0] | 4.5 [2.8, 6.7] | 5.4 [3.4, 9.4] |
| XLM-R, trained on both | 5.5 [3.1, 9.8] | 5.2 [2.9, 8.5] | 5.6 [3.5, 9.1] | 5.4 [3.2, 9.9] |
| mDeBERTa, trained on standard | 6.0 [3.7, 10.0] | 1.0 [0.3, 2.2] | 4.6 [2.6, 7.3] | 5.8 [3.6, 9.5] |
| mDeBERTa, trained on both | 6.5 [3.5, 9.2] | 4.8 [2.8, 7.4] | 4.8 [2.8, 7.8] | 6.3 [3.3, 9.0] |
| Surface features | 4.5 [2.5, 8.9] | 4.5 [2.4, 8.6] | 4.5 [2.4, 8.7] | 4.5 [2.5, 8.7] |

## Human matched passages flagged, 5% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 2.5 [0.0, 6.3] | 0.0 [0.0, 0.0] | 6.2 [2.2, 12.1] | 1.8 [0.0, 4.7] |
| Fast-DetectGPT, Qwen3-1.7B | 3.7 [0.0, 6.2] | 0.0 [0.0, 0.0] | 4.9 [1.2, 10.7] | 3.1 [0.0, 5.8] |
| Fast-DetectGPT, Llama-3.2-3B | 1.8 [0.0, 5.9] | 0.0 [0.0, 0.0] | 4.9 [2.2, 9.8] | 1.2 [0.0, 3.8] |
| Binoculars, Qwen3-1.7B pair | 4.3 [1.2, 7.0] | 0.0 [0.0, 0.0] | 6.2 [2.2, 11.7] | 3.1 [0.7, 5.5] |
| fakespot RoBERTa (English) | 1.2 [0.0, 4.1] | 1.2 [0.0, 4.5] | 3.1 [0.7, 7.8] | 0.6 [0.0, 3.2] |
| ChatGPT-detector RoBERTa (English) | 6.8 [3.1, 10.9] | 3.1 [0.0, 6.6] | 4.9 [1.2, 9.5] | 7.4 [3.7, 11.2] |
| XLM-R, trained on standard | 1.8 [0.2, 5.8] | 0.0 [0.0, 0.0] | 5.1 [2.5, 7.8] | 1.8 [0.2, 5.9] |
| XLM-R, trained on both | 1.8 [0.4, 4.5] | 2.3 [0.6, 5.6] | 3.1 [0.9, 6.0] | 2.1 [0.4, 4.5] |
| mDeBERTa, trained on standard | 3.1 [0.9, 7.0] | 0.2 [0.0, 1.7] | 4.5 [1.8, 9.0] | 2.7 [0.6, 5.9] |
| mDeBERTa, trained on both | 3.3 [0.7, 6.3] | 2.7 [0.7, 5.8] | 2.9 [0.8, 5.9] | 3.1 [0.6, 6.5] |
| Surface features | 3.1 [0.7, 6.6] | 3.1 [0.7, 6.6] | 3.1 [0.7, 6.6] | 3.1 [0.7, 6.6] |

## Human wiki passages flagged, 5% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 1.8 [0.2, 3.8] | 0.0 [0.0, 0.0] | 1.8 [0.5, 4.2] | 1.2 [0.2, 2.2] |
| Fast-DetectGPT, Qwen3-1.7B | 4.0 [1.5, 6.2] | 0.5 [0.0, 1.2] | 8.2 [5.0, 12.0] | 4.2 [1.5, 6.2] |
| Fast-DetectGPT, Llama-3.2-3B | 3.0 [1.0, 5.0] | 0.0 [0.0, 0.0] | 4.2 [1.8, 8.0] | 3.2 [0.8, 5.5] |
| Binoculars, Qwen3-1.7B pair | 4.2 [2.0, 6.5] | 0.5 [0.0, 1.2] | 6.2 [4.0, 10.0] | 4.0 [2.0, 6.2] |
| fakespot RoBERTa (English) | 7.2 [3.2, 11.2] | 9.2 [4.0, 13.8] | 14.8 [8.8, 24.8] | 6.2 [3.0, 10.5] |
| ChatGPT-detector RoBERTa (English) | 2.2 [0.5, 3.8] | 0.8 [0.0, 1.5] | 1.5 [0.2, 4.0] | 2.5 [0.5, 4.2] |
| XLM-R, trained on standard | 2.5 [0.8, 5.8] | 0.0 [0.0, 0.0] | 7.2 [4.4, 10.5] | 2.4 [0.8, 5.4] |
| XLM-R, trained on both | 2.9 [1.0, 5.6] | 2.4 [0.7, 4.9] | 3.1 [1.0, 5.4] | 2.7 [1.0, 5.2] |
| mDeBERTa, trained on standard | 1.8 [0.7, 3.7] | 0.2 [0.0, 1.1] | 4.2 [2.1, 7.1] | 1.7 [0.6, 3.4] |
| mDeBERTa, trained on both | 2.9 [1.1, 4.9] | 2.2 [0.9, 4.0] | 2.3 [0.8, 4.3] | 2.7 [1.0, 4.8] |
| Surface features | 0.8 [0.0, 2.8] | 0.8 [0.0, 2.5] | 0.8 [0.0, 2.5] | 0.8 [0.0, 2.8] |

## Human passages really typed without the letters, flagged, 5% threshold (%)

| Detector | As typed | As typed, folded threshold | Restored |
|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.0 [0.0, 0.0] | 5.8 [2.7, 10.4] | 0.3 [0.0, 1.0] |
| Fast-DetectGPT, Qwen3-1.7B | 0.3 [0.0, 0.9] | 7.8 [3.5, 17.3] | 0.9 [0.0, 2.5] |
| Fast-DetectGPT, Llama-3.2-3B | 0.0 [0.0, 0.0] | 6.1 [2.3, 9.8] | 0.6 [0.0, 1.4] |
| Binoculars, Qwen3-1.7B pair | 0.3 [0.0, 1.1] | 7.8 [4.0, 12.7] | 0.6 [0.0, 1.7] |
| fakespot RoBERTa (English) | 3.5 [1.3, 6.1] | 5.2 [2.6, 9.0] | 1.2 [0.3, 2.7] |
| ChatGPT-detector RoBERTa (English) | 2.9 [1.2, 5.1] | 5.2 [2.0, 9.2] | 7.0 [3.6, 10.5] |
| XLM-R, trained on standard | 0.0 [0.0, 0.0] | 17.7 [12.0, 23.5] | 0.2 [0.0, 0.6] |
| XLM-R, trained on both | 0.7 [0.1, 1.6] | 0.9 [0.1, 1.9] | 0.9 [0.1, 2.1] |
| mDeBERTa, trained on standard | 0.0 [0.0, 2.3] | 8.0 [3.4, 15.1] | 0.3 [0.0, 3.8] |
| mDeBERTa, trained on both | 0.2 [0.0, 1.2] | 0.4 [0.0, 1.4] | 0.2 [0.0, 0.9] |
| Surface features | 1.7 [0.3, 3.6] | 1.7 [0.3, 3.6] | 2.0 [0.3, 4.0] |

## Machine text caught, threshold at 1% of human calibration passages (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 4.1 [0.3, 7.4] | 0.0 [0.0, 0.0] | 0.6 [0.2, 3.7] | 3.3 [0.1, 5.8] |
| Fast-DetectGPT, Qwen3-1.7B | 5.6 [2.9, 8.8] | 0.1 [0.0, 0.3] | 0.7 [0.3, 1.7] | 5.2 [2.4, 7.9] |
| Fast-DetectGPT, Llama-3.2-3B | 21.3 [3.7, 27.2] | 0.1 [0.0, 0.3] | 2.4 [0.9, 4.6] | 18.2 [3.5, 23.6] |
| Binoculars, Qwen3-1.7B pair | 2.2 [0.9, 5.8] | 0.1 [0.0, 0.3] | 1.4 [0.6, 2.6] | 2.1 [0.9, 5.3] |
| fakespot RoBERTa (English) | 0.4 [0.0, 1.1] | 0.5 [0.1, 1.6] | 0.4 [0.1, 2.3] | 0.4 [0.0, 1.1] |
| ChatGPT-detector RoBERTa (English) | 0.3 [0.0, 0.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.5] |
| XLM-R, trained on standard | 83.5 [73.5, 90.2] | 0.3 [0.0, 1.0] | 12.8 [10.6, 15.4] | 83.3 [73.2, 90.0] |
| XLM-R, trained on both | 83.0 [73.7, 90.1] | 82.8 [73.4, 89.5] | 84.5 [76.5, 92.1] | 83.0 [73.8, 90.3] |
| mDeBERTa, trained on standard | 92.9 [88.0, 96.6] | 58.7 [44.8, 78.1] | 90.5 [87.7, 93.2] | 92.1 [86.9, 96.4] |
| mDeBERTa, trained on both | 92.5 [89.4, 96.0] | 92.4 [89.9, 95.8] | 92.7 [89.1, 95.8] | 92.4 [89.2, 95.9] |
| Surface features | 26.8 [1.2, 52.2] | 26.5 [1.1, 52.0] | 26.5 [1.1, 52.5] | 26.8 [1.2, 52.5] |

## Human web passages flagged, 1% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.4 [0.0, 1.8] | 0.0 [0.0, 0.0] | 0.2 [0.0, 1.2] | 0.4 [0.0, 1.2] |
| Fast-DetectGPT, Qwen3-1.7B | 2.9 [1.2, 5.0] | 0.0 [0.0, 0.0] | 0.8 [0.0, 2.1] | 2.9 [1.0, 5.3] |
| Fast-DetectGPT, Llama-3.2-3B | 2.5 [0.0, 4.4] | 0.0 [0.0, 0.0] | 1.8 [0.4, 4.5] | 2.3 [0.0, 3.9] |
| Binoculars, Qwen3-1.7B pair | 1.4 [0.4, 3.9] | 0.0 [0.0, 0.0] | 0.2 [0.0, 1.7] | 1.4 [0.4, 3.6] |
| fakespot RoBERTa (English) | 1.0 [0.2, 2.4] | 1.0 [0.2, 2.5] | 0.8 [0.0, 3.1] | 1.0 [0.2, 2.5] |
| ChatGPT-detector RoBERTa (English) | 1.4 [0.2, 3.6] | 0.2 [0.0, 1.2] | 0.8 [0.0, 1.9] | 1.2 [0.4, 3.6] |
| XLM-R, trained on standard | 1.8 [0.5, 3.7] | 0.0 [0.0, 0.0] | 1.0 [0.4, 2.4] | 1.7 [0.5, 3.6] |
| XLM-R, trained on both | 1.5 [0.4, 3.2] | 1.0 [0.3, 2.5] | 1.1 [0.3, 3.4] | 1.4 [0.3, 3.2] |
| mDeBERTa, trained on standard | 1.1 [0.3, 3.6] | 0.2 [0.0, 0.8] | 1.2 [0.4, 2.3] | 1.0 [0.3, 3.4] |
| mDeBERTa, trained on both | 1.1 [0.3, 3.0] | 1.2 [0.4, 2.6] | 1.3 [0.4, 2.6] | 1.1 [0.4, 2.7] |
| Surface features | 0.6 [0.0, 3.1] | 0.6 [0.0, 3.0] | 0.6 [0.0, 3.3] | 0.6 [0.0, 3.1] |

## Human matched passages flagged, 1% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.6 [0.0, 3.3] | 0.0 [0.0, 0.0] | 2.5 [0.0, 6.0] | 0.6 [0.0, 1.9] |
| Fast-DetectGPT, Qwen3-1.7B | 1.2 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.6 [0.0, 2.5] | 1.2 [0.0, 2.7] |
| Fast-DetectGPT, Llama-3.2-3B | 0.6 [0.0, 2.7] | 0.0 [0.0, 0.0] | 1.8 [0.0, 5.1] | 0.0 [0.0, 2.2] |
| Binoculars, Qwen3-1.7B pair | 0.0 [0.0, 2.5] | 0.0 [0.0, 0.0] | 0.6 [0.0, 2.3] | 0.0 [0.0, 1.8] |
| fakespot RoBERTa (English) | 0.6 [0.0, 1.9] | 0.6 [0.0, 1.9] | 0.6 [0.0, 1.9] | 0.6 [0.0, 1.9] |
| ChatGPT-detector RoBERTa (English) | 1.2 [0.0, 4.2] | 1.2 [0.0, 3.9] | 1.2 [0.0, 4.5] | 1.2 [0.0, 3.7] |
| XLM-R, trained on standard | 0.8 [0.0, 2.1] | 0.0 [0.0, 0.0] | 0.8 [0.0, 2.9] | 0.8 [0.0, 2.1] |
| XLM-R, trained on both | 0.6 [0.0, 1.9] | 0.4 [0.0, 2.3] | 1.0 [0.0, 2.6] | 0.6 [0.0, 1.9] |
| mDeBERTa, trained on standard | 0.6 [0.0, 2.1] | 0.0 [0.0, 0.0] | 0.4 [0.0, 2.1] | 0.6 [0.0, 2.1] |
| mDeBERTa, trained on both | 0.6 [0.0, 2.2] | 0.6 [0.0, 2.2] | 0.6 [0.0, 2.2] | 0.6 [0.0, 2.1] |
| Surface features | 1.2 [0.0, 4.0] | 1.2 [0.0, 4.0] | 1.2 [0.0, 4.1] | 1.2 [0.0, 4.0] |

## Human wiki passages flagged, 1% threshold (%)

| Detector | Standard | Folded | Folded, own threshold | Restored |
|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.2 [0.0, 0.8] | 0.0 [0.0, 0.0] | 0.5 [0.0, 1.5] | 0.2 [0.0, 0.8] |
| Fast-DetectGPT, Qwen3-1.7B | 2.0 [0.8, 3.8] | 0.2 [0.0, 0.8] | 2.8 [0.5, 5.8] | 1.8 [0.5, 3.5] |
| Fast-DetectGPT, Llama-3.2-3B | 1.5 [0.0, 2.8] | 0.0 [0.0, 0.0] | 1.2 [0.2, 3.0] | 1.2 [0.0, 2.5] |
| Binoculars, Qwen3-1.7B pair | 1.0 [0.0, 2.8] | 0.0 [0.0, 0.0] | 2.8 [1.2, 5.2] | 1.0 [0.0, 3.0] |
| fakespot RoBERTa (English) | 1.8 [0.2, 4.0] | 2.2 [0.8, 4.8] | 2.0 [0.8, 6.3] | 2.0 [0.2, 4.0] |
| ChatGPT-detector RoBERTa (English) | 0.2 [0.0, 1.0] | 0.2 [0.0, 0.8] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] |
| XLM-R, trained on standard | 0.1 [0.0, 0.8] | 0.0 [0.0, 0.0] | 1.3 [0.5, 3.3] | 0.1 [0.0, 0.7] |
| XLM-R, trained on both | 0.3 [0.0, 1.1] | 0.2 [0.0, 0.7] | 0.2 [0.0, 1.1] | 0.3 [0.0, 1.2] |
| mDeBERTa, trained on standard | 0.1 [0.0, 1.1] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.2] | 0.1 [0.0, 0.8] |
| mDeBERTa, trained on both | 0.2 [0.0, 1.2] | 0.4 [0.0, 1.3] | 0.4 [0.0, 1.4] | 0.2 [0.0, 1.2] |
| Surface features | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] |

## Human passages really typed without the letters, flagged, 1% threshold (%)

| Detector | As typed | As typed, folded threshold | Restored |
|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.0 [0.0, 0.0] | 0.6 [0.0, 3.7] | 0.0 [0.0, 0.0] |
| Fast-DetectGPT, Qwen3-1.7B | 0.0 [0.0, 0.0] | 1.5 [0.0, 4.7] | 0.0 [0.0, 0.7] |
| Fast-DetectGPT, Llama-3.2-3B | 0.0 [0.0, 0.0] | 1.5 [0.0, 4.0] | 0.0 [0.0, 0.0] |
| Binoculars, Qwen3-1.7B pair | 0.0 [0.0, 0.0] | 2.0 [0.3, 4.6] | 0.0 [0.0, 0.0] |
| fakespot RoBERTa (English) | 1.5 [0.3, 3.2] | 1.5 [0.3, 3.9] | 0.6 [0.0, 1.7] |
| ChatGPT-detector RoBERTa (English) | 1.7 [0.6, 3.8] | 2.6 [0.7, 4.8] | 2.3 [0.6, 4.7] |
| XLM-R, trained on standard | 0.0 [0.0, 0.0] | 4.2 [1.8, 9.2] | 0.0 [0.0, 0.0] |
| XLM-R, trained on both | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.2] | 0.0 [0.0, 0.2] |
| mDeBERTa, trained on standard | 0.0 [0.0, 0.0] | 0.9 [0.0, 3.0] | 0.0 [0.0, 0.0] |
| mDeBERTa, trained on both | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Surface features | 0.3 [0.0, 1.4] | 0.3 [0.0, 1.5] | 0.3 [0.0, 1.4] |

## Naturally typed minus rule-folded passages of the same sites, flagged (points, 5% threshold)

| Detector | Standard threshold | Folded threshold |
|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.0 [0.0, 0.0] | -0.4 [-6.0, 4.7] |
| Fast-DetectGPT, Qwen3-1.7B | 0.3 [0.0, 0.9] | 2.9 [-1.1, 9.8] |
| Fast-DetectGPT, Llama-3.2-3B | 0.0 [0.0, 0.0] | 1.1 [-4.1, 4.2] |
| Binoculars, Qwen3-1.7B pair | 0.3 [0.0, 1.1] | 1.7 [-3.0, 6.3] |
| fakespot RoBERTa (English) | 2.2 [-1.1, 4.8] | 2.1 [-2.0, 5.3] |
| ChatGPT-detector RoBERTa (English) | -0.2 [-3.9, 3.7] | 0.3 [-4.2, 4.2] |
| XLM-R, trained on standard | 0.0 [0.0, 0.0] | 12.5 [7.4, 17.8] |
| XLM-R, trained on both | -1.6 [-4.8, 0.0] | -2.2 [-5.0, -0.0] |
| mDeBERTa, trained on standard | -0.2 [-0.7, 1.1] | 3.5 [-0.4, 8.1] |
| mDeBERTa, trained on both | -2.5 [-5.2, -0.5] | -2.5 [-5.3, -0.5] |
| Surface features | -1.4 [-5.0, 1.5] | -1.4 [-5.0, 1.4] |

## AUROC, human web + matched + wiki against machine

| Detector | Standard | Folded | Restored |
|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.7616 | 0.6623 | 0.7674 |
| Fast-DetectGPT, Qwen3-1.7B | 0.6676 | 0.4108 | 0.6685 |
| Fast-DetectGPT, Llama-3.2-3B | 0.84 | 0.488 | 0.8341 |
| Binoculars, Qwen3-1.7B pair | 0.6669 | 0.4587 | 0.6672 |
| fakespot RoBERTa (English) | 0.6236 | 0.6651 | 0.6262 |
| ChatGPT-detector RoBERTa (English) | 0.4691 | 0.466 | 0.4692 |
| XLM-R, trained on standard | 0.9897 | 0.5014 | 0.9892 |
| XLM-R, trained on both | 0.9865 | 0.9838 | 0.9863 |
| mDeBERTa, trained on standard | 0.9943 | 0.988 | 0.9946 |
| mDeBERTa, trained on both | 0.9938 | 0.9931 | 0.9939 |
| Surface features | 0.9542 | 0.9546 | 0.9545 |

## Machine text caught by subset, 5% threshold (%)

| Detector | Seen generators, standard | Seen generators, folded | Unseen generators, standard | Unseen generators, folded | Topic prompt, standard | Topic prompt, folded | Continuation prompt, standard | Continuation prompt, folded | Missed by surface baseline, standard | Missed by surface baseline, folded |
|---|---|---|---|---|---|---|---|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 14.8 | 0.1 | 29.4 | 0.2 | 16.9 | 0.1 | 24.3 | 0.1 | 23.0 | 0.0 |
| Fast-DetectGPT, Qwen3-1.7B | 14.9 | 0.2 | 14.4 | 0.5 | 12.3 | 0.1 | 17.1 | 0.5 | 16.3 | 0.4 |
| Fast-DetectGPT, Llama-3.2-3B | 33.9 | 0.1 | 37.2 | 0.2 | 33.7 | 0.0 | 36.7 | 0.3 | 37.6 | 0.2 |
| Binoculars, Qwen3-1.7B pair | 14.0 | 0.4 | 10.5 | 0.3 | 10.9 | 0.1 | 14.3 | 0.7 | 16.7 | 0.6 |
| fakespot RoBERTa (English) | 2.9 | 2.1 | 2.2 | 3.0 | 2.4 | 2.4 | 2.8 | 2.5 | 2.2 | 3.2 |
| ChatGPT-detector RoBERTa (English) | 1.4 | 0.1 | 2.8 | 0.0 | 1.7 | 0.0 | 2.3 | 0.1 | 2.2 | 0.2 |
| XLM-R, trained on standard | 98.7 | 4.2 | 91.8 | 2.1 | 98.8 | 2.8 | 93.1 | 3.9 | 89.0 | 1.5 |
| XLM-R, trained on both | 98.5 | 98.5 | 90.9 | 89.8 | 98.1 | 97.7 | 92.8 | 92.4 | 87.9 | 86.7 |
| mDeBERTa, trained on standard | 99.3 | 95.3 | 95.5 | 77.8 | 99.7 | 91.2 | 95.8 | 85.4 | 93.6 | 73.0 |
| mDeBERTa, trained on both | 99.3 | 99.2 | 95.9 | 95.2 | 99.6 | 99.5 | 96.3 | 95.7 | 94.2 | 93.3 |
| Surface features | 68.1 | 67.9 | 65.8 | 65.3 | 68.5 | 68.3 | 65.8 | 65.4 | 0.0 | 0.0 |

## Range over seeds: machine text caught, 5% threshold (%)

| Detector | Standard | Folded | Restored |
|---|---|---|---|
| XLM-R, trained on standard | 95.7, 95.7, 96.3 | 2.1, 2.8, 5.3 | 95.5, 95.6, 96.4 |
| XLM-R, trained on both | 94.5, 95.7, 96.1 | 95.4, 94.3, 95.4 | 94.5, 95.7, 96.2 |
| mDeBERTa, trained on standard | 98.2, 97.4, 97.7 | 91.7, 87.9, 85.3 | 98.1, 97.1, 97.7 |
| mDeBERTa, trained on both | 97.7, 97.6, 98.5 | 97.9, 97.4, 97.6 | 97.7, 97.6, 98.5 |

## Public detectors at their own cut-off: share called machine (%)

| Detector | Human standard | Human folded | Human naturally typed | Machine standard | Machine folded |
|---|---|---|---|---|---|
| fakespot RoBERTa (English) | 36.5 | 32.1 | 16.8 | 52.2 | 53.2 |
| ChatGPT-detector RoBERTa (English) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Effect of passage 2332: naturally typed passages flagged (%)

| Detector | Left out | Kept |
|---|---|---|
| Fast-DetectGPT, mGPT-1.3B-az | 0.00 | 0.00 |
| Fast-DetectGPT, Qwen3-1.7B | 0.29 | 0.29 |
| Fast-DetectGPT, Llama-3.2-3B | 0.00 | 0.00 |
| Binoculars, Qwen3-1.7B pair | 0.29 | 0.29 |
| fakespot RoBERTa (English) | 3.48 | 3.47 |
| ChatGPT-detector RoBERTa (English) | 2.90 | 3.18 |
| XLM-R, trained on standard | 0.00 | 0.00 |
| XLM-R, trained on both | 0.68 | 0.67 |
| mDeBERTa, trained on standard | 0.00 | 0.00 |
| mDeBERTa, trained on both | 0.19 | 0.19 |
| Surface features | 1.74 | 1.73 |
