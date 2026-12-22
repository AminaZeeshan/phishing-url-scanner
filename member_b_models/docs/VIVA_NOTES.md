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
Training data updates parameters. Validation data is used for early stopping and selecting a decision threshold. Test data is held out until final evaluation. Never tune the threshold on the test set.

A threshold of 0.5 is not automatically optimal. This project selects the threshold with the highest validation recall while keeping false-positive rate at or below 5%. The selected threshold is then frozen and evaluated once on test data.

## Metrics
- Accuracy: fraction of all predictions correct; can hide poor minority-class detection.
- Precision: among URLs flagged malicious, how many are malicious.
- Recall: among all malicious URLs, how many are detected.
- FPR: fraction of benign URLs incorrectly flagged.
- PR-AUC: summarizes precision-recall trade-off and is informative when classes are imbalanced.
- ROC-AUC: ranking ability across thresholds.
- Brier score: mean squared error between predicted probability and true 0/1 label.
- Confusion matrix: TN, FP, FN, TP.

## Attribution and limitations
The logistic model's signed feature contribution proxy is x_i*w_i. The MLP report uses first-layer average weights as a lightweight input-sensitivity proxy; it is **not SHAP** and should not be presented as a causal explanation. These are offline URL-string features. The scanner does not visit URLs or fetch live DNS, page scripts, redirects, WHOIS or remote reputation data. RAG explanations are a separate read-only sidecar and cannot change the model's verdict.

## Test expectations
Gradient checks compare analytical gradients with finite differences. The target relative error is below 1e-6. Tiny-batch tests check whether models can overfit a simple separable dataset. Save/load tests check prediction parity. Fixed random seeds support reproducibility.
