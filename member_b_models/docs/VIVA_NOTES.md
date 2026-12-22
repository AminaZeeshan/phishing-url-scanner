# Member B — Model & Math Viva Notes

## Project role
Member B builds the predictive model from scratch with NumPy. The model receives the 28 numeric URL features prepared by Member A. Label mapping: **0 = benign**, **1 = malicious**. The supplied train, validation and test arrays are already standardized; do not scale them again.

## Logistic Regression
For input vector x, weights w and bias b:
- Linear score: z = xw + b
- Sigmoid: p = 1 / (1 + exp(-z))
- Binary cross-entropy: -[y log(p) + (1-y) log(1-p)]
- L2 penalty: (lambda/2) * sum(w²)
- Gradients: dW = Xᵀ(p-y)/m + lambda*w; db = sum(p-y)/m

With class weighting, each row's loss/gradient is multiplied by its class weight and normalized by the sum of sample weights. The positive class can receive a larger weight when missing malicious URLs is more costly.

## MLP architecture and backpropagation
Architecture: **28 → 64 → 32 → 1**.
- Hidden layers use ReLU: max(0,z).
- Output layer uses sigmoid to produce malicious probability.
- He initialization uses standard deviation sqrt(2/fan_in), suitable for ReLU layers.
- Forward pass computes Z = AW + b, then applies activation.
- Backpropagation starts at output: delta = (p-y)/m (with sample weights); each layer computes dW = A_previousᵀ delta + lambda W and db = sum(delta). Hidden delta is propagated through Wᵀ and multiplied by the ReLU derivative (Z > 0).
- Adam keeps moving averages of gradients and squared gradients to adapt update sizes.

## Validation, test and threshold choice
Training data updates parameters. Validation data is used for early stopping and selecting decision thresholds. Test data is held out until final evaluation. Never tune thresholds on the test set.

A threshold of 0.5 is not automatically optimal. The classifier selects the threshold with the highest validation recall while keeping false-positive rate at or below 5%. The selected threshold is frozen and evaluated on test data.

For risk tiers, the low-to-medium boundary is selected at a validation FPR cap of 5%, and the medium-to-high boundary at a validation FPR cap of 1%. These are operating-policy bands, not calibrated probability labels.

## Metrics
- Accuracy: fraction of all predictions correct; can hide poor minority-class detection.
- Precision: among URLs flagged malicious, how many are malicious.
- Recall: among all malicious URLs, how many are detected.
- FPR: fraction of benign URLs incorrectly flagged.
- PR-AUC: summarizes precision-recall trade-off and is informative when classes are imbalanced.
- ROC-AUC: ranking ability across thresholds.
- Brier score: mean squared error between predicted probability and true 0/1 label.
- Confusion matrix: TN, FP, FN, TP.

## Feature attribution and limitations
For Logistic Regression, the signed contribution to the logit is x_i*w_i. For the MLP, input gradients are propagated backward through the ReLU layers; multiplying each input feature by its local logit gradient gives a first-order contribution relative to the zero baseline (the mean in standardized feature space). Global importance is the mean absolute contribution over the evaluated rows. These explanations are local approximations, **not causal explanations and not SHAP values**.

Error analysis records false-positive and false-negative test indices, model scores, feature values and top contributing features. The handoff arrays do not include raw URL strings, so these rows cannot be mapped to original URLs from Member B's files alone.

The classifier uses offline URL-string features only. It does not visit URLs or fetch live DNS, page scripts, redirects, WHOIS or remote reputation data. RAG explanations are a separate read-only sidecar and cannot change the model's score or verdict.

## Test expectations
Gradient checks compare analytical gradients with finite differences. The target relative error is below 1e-6. Tiny-batch tests check whether models can overfit a simple separable dataset. Save/load tests check prediction parity. Fixed random seeds support reproducibility.
