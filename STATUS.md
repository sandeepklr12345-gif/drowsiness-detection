# NeuroDrive project status

## Initial audit, 4 December 2026

The original dashboard links to filenames that differ from the tracked pages. The drowsiness implementation measures eye aspect ratio, but references a developer-specific predictor and sound path. The bundled landmark predictor loads locally. The voice and combined-score pages contain placeholders.

The previous expression trainer mixed FER images from the train and test sets. Its three output names cannot establish driver fatigue or stress. The development target is facial expression classification evaluated on the original FER2013 test split, with a separate time-based eye-closure indicator.
