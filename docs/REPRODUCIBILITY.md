# Reproducibility protocol

## Source-region training

The release implements the manuscript protocol directly.

1. Use the eight fixed node factors in `configs/paper_htgat.yaml`.
2. Keep surface runoff, drainage, river, and adjacency as four separate relation graphs.
3. Fit node and relation-specific edge scaling on training nodes and within-training edges only.
4. Remove graph edges that cross train, tune, test, or 300 m gap boundaries.
5. Train with weighted binary cross entropy, Adam, a maximum of 300 epochs, StepLR, dropout 0.1, attention dropout 0.1, and gradient clipping at 1.0.
6. Evaluate tune loss every two epochs. Early stopping occurs after 30 validation checks without a loss decrease of at least 0.0001.
7. Retain the checkpoint with the highest tune-set F1 score.
8. Select the operating threshold on the source tune set by maximum balanced accuracy over 0.10-0.90 in 0.01 increments.
9. Evaluate the source test partition once with the retained checkpoint and fixed source threshold.
10. Repeat the fivefold spatial cross-validation with the five paired sampling and model seeds in the configuration.

## Frozen external inference

External inference requires the 25 source checkpoints produced above. For each paired repeat, the five fold-specific probability fields are averaged. The five source tune thresholds are also averaged within that repeat and used unchanged for threshold-dependent external metrics.

The external node attributes are transformed with the source checkpoint's training statistics. External relation attributes are transformed with the corresponding source relation statistics. No external label is read until all frozen predictions are complete.

The primary map output is the raw flood susceptibility index (`FSI`) in the range 0-1. The repository does not create optimized risk classes or replace the model's sigmoid output with a locally fitted output head.

## Explicitly excluded procedures

The following procedures are outside the manuscript's external-validation design and are intentionally absent:

- spatial calibration subsets in Tongzhou;
- Tongzhou-label-based threshold adjustment;
- output-head fitting or fine-tuning on Tongzhou labels;
- Platt, isotonic, temperature, or other external probability calibration;
- soft-label training targets and confidence-based sample weights;
- the conservative equal-prior mixing gate, relation dropout, and fusion regularizers from exploratory enhanced code;
- regional adaptation result tables and optimized post-processed FSI layers.

External labels are retained only for evaluation of already frozen predictions.
