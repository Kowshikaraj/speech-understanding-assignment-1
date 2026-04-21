# Ethical Auditing & Privacy Preserving Speech

## Dataset Audit
We audited the dataset for gender representation bias.
Results showed balanced representation between male and female speakers.
The audit plot is included in audit_plots.pdf.

## Privacy Preserving Module
We implemented a pitch-based transformation to obfuscate biometric
characteristics such as gender while preserving linguistic content.
Example transformed audio is provided in examples/modified.wav.

## Fairness Loss
We implemented a fairness-aware training loop with an additional
penalty term to reduce performance gap between demographic groups.

## Evaluation
The fairness-aware model showed stable training and reduced bias
penalty across epochs.

## Ethical Considerations
The proposed approach improves privacy by masking identity-related
features while preserving intelligibility.