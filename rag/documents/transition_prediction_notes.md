# Phase Transition Prediction Notes

Single-point transition temperature prediction can be risky for experimental control because local noise or sparse sampling may shift the estimate. A safer strategy is interval prediction.

Quantile Gradient Boosting Decision Trees can train three regressors at alpha = 0.25, 0.50, and 0.75. The outputs form a lower bound, median estimate, and upper bound. The interval width reflects uncertainty and also provides an operational buffer for adaptive cooling.

Useful features include maximum conductivity gradient, second-order curvature, monotonicity score, endpoint conductivity position, segment mean ratio, and normalized curve area.
