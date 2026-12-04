# NeuroDrive project status

## Initial audit, 4 December 2026

The original dashboard links to filenames that differ from the tracked pages. The drowsiness implementation measures eye aspect ratio, but references a developer-specific predictor and sound path. The bundled landmark predictor loads locally. The voice and combined-score pages contain placeholders.

The previous expression trainer mixed FER images from the train and test sets. Its three output names cannot establish driver fatigue or stress. The development target is facial expression classification evaluated on the original FER2013 test split, with a separate time-based eye-closure indicator.

## Implemented and checked

- The seven-class expression model ships with trained weights. Reproduction used 28,709 train images and 7,178 test images. Test accuracy was 45.42% and macro F1 was 0.3848.
- Both Streamlit monitor pages opened from the dashboard. A prerecorded face sequence passed through their camera-reading code and produced eye measurements. The combined page also returned expression labels.
- An eight-frame AVI passed through the upload-processing path. All frames were decoded, and a blank scene produced unavailable tracking.
- Automated closure tests covered threshold crossing, reopening, missing landmarks and a sampling gap.
- Physical webcam operation, audible playback, on-road performance and fatigue accuracy on labeled drivers remain unverified. Voice fatigue and combined risk scoring remain planned.
