# CRANE: Conformal Prediction Framework for Multimodal Sentiment Regression

Distribution-free prediction intervals with finite-sample coverage guarantees for multimodal sentiment analysis (MSA).

## Overview

CRANE applies conformal prediction to benchmark MSA regression tasks (CMU-MOSI, CMU-MOSEI, CH-SIMS v2) using a calibration-preserving protocol that correctly isolates the calibration set from model selection. The main result: uncalibrated MC Dropout intervals cover ~30% of test labels at a 90% target; conformal calibration restores coverage to 89–92% across all three datasets and four CP variants.

## License

See [LICENSE](LICENSE).
