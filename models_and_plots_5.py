# models_and_plots_5.py – final corrected version with working CNN wrapper

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.linear_model import LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, AdaBoostRegressor, GradientBoostingRegressor

# Optional XGBoost
try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

# Optional LightGBM
try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False

# Optional CatBoost
try:
    from catboost import CatBoostRegressor
    _HAS_CATBOOST = True
except ImportError:
    _HAS_CATBOOST = False

# Optional Keras (for CNN)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

# ---------------------------------------------------------------------
# Utility: regression line, SEs, prediction intervals
# ---------------------------------------------------------------------
def _fit_regression_line(x, y):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    n = len(x)
    X_design = np.column_stack([np.ones_like(x), x])
    beta_hat, residuals_sum, rank, svals = np.linalg.lstsq(X_design, y, rcond=None)
    a, b = beta_hat
    y_hat = X_design @ beta_hat
    residuals = y - y_hat
    dof = n - 2
    s2 = np.sum(residuals ** 2) / dof
    s = np.sqrt(s2)
    XtX_inv = np.linalg.inv(X_design.T @ X_design)
    var_a = s2 * XtX_inv[0, 0]
    var_b = s2 * XtX_inv[1, 1]
    se_a = np.sqrt(var_a)
    se_b = np.sqrt(var_b)
    r2 = r2_score(y, y_hat)
    return a, b, se_a, se_b, r2, y_hat, residuals, s

def _prediction_interval(x_new, x, y_hat, residuals, alpha=0.05):
    x = np.asarray(x).ravel()
    x_new = np.asarray(x_new).ravel()
    n = len(x)
    X_design = np.column_stack([np.ones_like(x), x])
    beta_hat, residuals_sum, rank, svals = np.linalg.lstsq(X_design, y_hat, rcond=None)
    dof = n - 2
    s2 = np.sum(residuals ** 2) / dof
    XtX_inv = np.linalg.inv(X_design.T @ X_design)
    t_val = stats.t.ppf(1 - alpha / 2, df=dof)
    lower = []
    upper = []
    for xv in x_new:
        u = np.array([1.0, xv])
        var_yhat = s2 * (1.0 + u @ XtX_inv @ u)
        se_pred = np.sqrt(var_yhat)
        y_pred = beta_hat @ u
        lower.append(y_pred - t_val * se_pred)
        upper.append(y_pred + t_val * se_pred)
    return np.array(lower), np.array(upper)

# ---------------------------------------------------------------------
# Plot: Actual vs Predicted with prediction intervals
# ---------------------------------------------------------------------
def plot_pred_vs_true_with_prediction_interval(
    y_true, y_pred, set_name="Train", target_name="Y", save_path=None,
    object_indices=None, show_identity_line=True,
):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    a, b, se_a, se_b, r2, y_hat, residuals, s = _fit_regression_line(y_true, y_pred)
    x_grid = np.linspace(y_true.min(), y_true.max(), 200)
    y_grid = a + b * x_grid
    lower_95, upper_95 = _prediction_interval(x_grid, y_true, y_hat, residuals, alpha=0.05)
    lower_99, upper_99 = _prediction_interval(x_grid, y_true, y_hat, residuals, alpha=0.01)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, color="black", alpha=0.7, label="Samples")
    if object_indices is None:
        object_indices = np.arange(len(y_true))
    for (xt, yp, idx) in zip(y_true, y_pred, object_indices):
        ax.annotate(str(idx), (xt, yp), fontsize=8, alpha=0.7)
    if show_identity_line:
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "k--", label="1:1 line", alpha=0.6)
    ax.plot(x_grid, y_grid, color="blue", label="Regression line")
    ax.fill_between(x_grid, lower_95, upper_95, color="blue", alpha=0.2, label="95% PI")
    ax.fill_between(x_grid, lower_99, upper_99, color="red", alpha=0.15, label="99% PI")
    ax.set_xlabel(f"Actual {target_name}")
    ax.set_ylabel(f"Predicted {target_name}")
    ax.set_title(f"{set_name} set: Actual vs Predicted ({target_name})")
    textstr = (f"Pred = a + b * Actual\n"
               f"a = {a:.4g} ± {se_a:.3g}\n"
               f"b = {b:.4g} ± {se_b:.3g}\n"
               f"R² = {r2:.4f}")
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    if save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()

# ---------------------------------------------------------------------
# Residual analysis
# ---------------------------------------------------------------------
def residual_normality_report(residuals):
    residuals = np.asarray(residuals).ravel()
    try:
        shapiro_stat, shapiro_p = stats.shapiro(residuals)
    except Exception:
        shapiro_stat, shapiro_p = np.nan, np.nan
    try:
        dagostino_stat, dagostino_p = stats.normaltest(residuals)
    except Exception:
        dagostino_stat, dagostino_p = np.nan, np.nan
    return {
        "shapiro_stat": shapiro_stat,
        "shapiro_p": shapiro_p,
        "dagostino_stat": dagostino_stat,
        "dagostino_p": dagostino_p,
    }

def plot_residual_analysis(residuals, set_name="Train", target_name="Y", save_prefix=None):
    residuals = np.asarray(residuals).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(residuals, kde=True, ax=axes[0], color="C0", edgecolor="black")
    axes[0].set_title(f"{set_name} residuals ({target_name}): Histogram + KDE")
    axes[0].set_xlabel("Residual")
    axes[0].set_ylabel("Count")
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title(f"{set_name} residuals ({target_name}): Q-Q plot")
    fig.tight_layout()
    if save_prefix is not None:
        out_path = f"{save_prefix}_residuals.png"
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()

# ---------------------------------------------------------------------
# PCA + Hotelling T² and Q-residuals
# ---------------------------------------------------------------------
def fit_pca(X, n_components=None):
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)
    loadings = pca.components_.T
    return pca, scores, loadings

def compute_T2_Q(X, pca):
    scores = pca.transform(X)
    X_hat = pca.inverse_transform(scores)
    residuals = X - X_hat
    Q = np.sum(residuals ** 2, axis=1)
    eigenvalues = pca.explained_variance_
    eigenvalues_safe = np.where(eigenvalues < 1e-12, np.inf, eigenvalues)
    with np.errstate(divide='ignore', invalid='ignore'):
        T2 = np.sum((scores ** 2) / eigenvalues_safe, axis=1)
    T2 = np.nan_to_num(T2, nan=0.0, posinf=0.0)
    return T2, Q, scores

def plot_Q_vs_T2(T2, Q, set_name="Train", save_path=None, object_indices=None):
    T2 = np.asarray(T2).ravel()
    Q = np.asarray(Q).ravel()
    if object_indices is None:
        object_indices = np.arange(len(T2))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(T2, Q, c="C0", alpha=0.7)
    for t2_val, q_val, idx in zip(T2, Q, object_indices):
        ax.annotate(str(idx), (t2_val, q_val), fontsize=8, alpha=0.7)
    ax.set_xlabel("Hotelling's T²")
    ax.set_ylabel("Q-residuals")
    ax.set_title(f"{set_name} set: Hotelling's T² vs Q-residuals")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()

def plot_pca_scores_three_sets(X_train, X_val, X_test, output_dir, model_label="model"):
    os.makedirs(output_dir, exist_ok=True)
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    pca = PCA(n_components=2)
    scores_tr = pca.fit_transform(X_train)
    scores_va = pca.transform(X_val)
    scores_te = pca.transform(X_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(scores_tr[:, 0], scores_tr[:, 1], c="blue", marker="o", label="Train", alpha=0.7)
    ax.scatter(scores_va[:, 0], scores_va[:, 1], c="green", marker="s", label="Validation", alpha=0.7)
    ax.scatter(scores_te[:, 0], scores_te[:, 1], c="red", marker="^", label="Test", alpha=0.7)
    ax.set_xlabel("PC1 score")
    ax.set_ylabel("PC2 score")
    ax.set_title(f"PCA Score Plot – {model_label}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = os.path.join(output_dir, f"PCA_score_plot_{model_label}.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

def plot_pls_press_vs_lv(X_train, y_train, max_lv, output_dir, target_name="Y", n_splits=5, random_state=42):
    os.makedirs(output_dir, exist_ok=True)
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    n_samples, n_features = X_train.shape
    max_lv = int(max_lv)
    max_lv = max(1, min(max_lv, n_features, n_samples - 1))
    n_splits = min(int(n_splits), n_samples)
    if n_splits < 2:
        n_splits = 2
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    press_values = []
    lvs = np.arange(1, max_lv + 1)
    for n_comp in lvs:
        y_cv_pred = np.zeros_like(y_train, dtype=float)
        for tr_idx, va_idx in kf.split(X_train):
            pls = PLSRegression(n_components=n_comp)
            pls.fit(X_train[tr_idx], y_train[tr_idx])
            y_cv_pred[va_idx] = pls.predict(X_train[va_idx]).ravel()
        press = np.sum((y_train - y_cv_pred) ** 2)
        press_values.append(press)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lvs, press_values, marker="o")
    ax.set_xlabel("Number of latent variables")
    ax.set_ylabel("PRESS")
    ax.set_title(f"PLS PRESS vs LV – {target_name}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = os.path.join(output_dir, f"PLS_PRESS_vs_LV_{target_name}.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------
# Williams plot
# ---------------------------------------------------------------------
def _compute_leverage_from_X(X):
    if X.shape[0] == 0:
        return np.array([])
    pca = PCA(n_components=min(10, X.shape[1], X.shape[0]-1))
    X = pca.fit_transform(X)
    n_samples = X.shape[0]
    X_star = np.column_stack([np.ones((n_samples, 1)), X])
    XtX_inv = np.linalg.pinv(X_star.T @ X_star)
    H = X_star @ XtX_inv @ X_star.T
    h = np.diag(H)
    h = np.clip(h, 0.0, 1.0)
    return h

def plot_williams_plot(
    X_train, y_train, y_train_pred, idx_train,
    X_val, y_val, y_val_pred, idx_val,
    X_test, y_test, y_test_pred, idx_test,
    output_dir, target_name="Y", model_label="model", h_cutoff=None
):
    os.makedirs(output_dir, exist_ok=True)
    y_train = np.asarray(y_train, dtype=float).ravel()
    y_train_pred = np.asarray(y_train_pred, dtype=float).ravel()
    y_test = np.asarray(y_test, dtype=float).ravel()
    y_test_pred = np.asarray(y_test_pred, dtype=float).ravel()
    resid_train = y_train - y_train_pred
    s = np.std(resid_train, ddof=1)
    if not np.isfinite(s) or s == 0:
        s = 1e-12
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    if X_val is not None:
        X_val = np.asarray(X_val, dtype=float)
    if X_val is not None:
        X_all = np.vstack([X_train, X_val, X_test])
    else:
        X_all = np.vstack([X_train, X_test])
    h_all = _compute_leverage_from_X(X_all)
    n_tr = X_train.shape[0]
    n_te = X_test.shape[0]
    h_tr = h_all[:n_tr]
    h_te = h_all[-n_te:]
    if X_val is not None:
        n_va = X_val.shape[0]
        h_va = h_all[n_tr:n_tr + n_va]
    else:
        n_va = 0
        h_va = np.array([])
    sr_tr = (y_train - y_train_pred) / s
    sr_te = (y_test - y_test_pred) / s
    if X_val is not None:
        y_val = np.asarray(y_val, dtype=float).ravel()
        y_val_pred = np.asarray(y_val_pred, dtype=float).ravel()
        sr_va = (y_val - y_val_pred) / s
    else:
        sr_va = np.array([])
    n, p = X_all.shape
    if h_cutoff is None:
        h_cutoff = 3.0 * (p + 1) / max(n, 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axhline(0, color="gray", lw=1, linestyle="--")
    ax.axhline(3, color="red", lw=1, linestyle="--")
    ax.axhline(-3, color="red", lw=1, linestyle="--")
    ax.axvline(h_cutoff, color="orange", lw=1, linestyle="--")
    ax.scatter(h_tr, sr_tr, c="blue", marker="o", label="Train", alpha=0.7)
    if X_val is not None:
        ax.scatter(h_va, sr_va, c="green", marker="s", label="Validation", alpha=0.7)
    ax.scatter(h_te, sr_te, c="red", marker="^", label="Test", alpha=0.7)
    for h, sr, idx in zip(h_tr, sr_tr, idx_train):
        ax.annotate(str(idx), (h, sr), fontsize=8, alpha=0.65)
    if X_val is not None:
        for h, sr, idx in zip(h_va, sr_va, idx_val):
            ax.annotate(str(idx), (h, sr), fontsize=8, alpha=0.65)
    for h, sr, idx in zip(h_te, sr_te, idx_test):
        ax.annotate(str(idx), (h, sr), fontsize=8, alpha=0.65)
    ax.set_xlabel("Leverage (h)")
    ax.set_ylabel("Standardized residuals")
    ax.set_title(f"Williams Plot – {model_label} – {target_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = os.path.join(output_dir, f"Williams_plot_{model_label}_{target_name}.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------
# CNN Wrapper (corrected – accepts all hyperparameters)
# ---------------------------------------------------------------------
class CNNRegressorWrapper:
    """
    1D CNN regressor for spectral data with a scikit-learn-like interface.
    """
    def __init__(
        self,
        input_length=None,
        n_outputs=1,
        conv_layers=3,
        base_filters=32,
        kernel_size=7,
        pool_size=2,
        dense_units=128,
        dropout_rate=0.2,
        batch_norm=True,
        batch_size=32,
        epochs=800,
        validation_split=0.0,
        patience=200,
        verbose=0,
        random_state=42,
        learning_rate=1e-3,
        **kwargs  # accept any extra arguments to be safe
    ):
        if not _HAS_TF:
            raise ImportError("TensorFlow / Keras not installed. Install `tensorflow` to use CNNRegressorWrapper.")
        self.input_length = input_length
        self.n_outputs = n_outputs
        self.conv_layers = conv_layers
        self.base_filters = base_filters
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        self.patience = patience
        self.verbose = verbose
        self.random_state = random_state
        self.learning_rate = learning_rate
        self._model = None
        self._history = None

    def _build_model(self, input_length, n_outputs):
        tf.keras.utils.set_random_seed(self.random_state)
        inputs = layers.Input(shape=(input_length, 1))
        x = inputs
        filters = self.base_filters
        for i in range(self.conv_layers):
            x = layers.Conv1D(
                filters=filters,
                kernel_size=self.kernel_size,
                padding="same",
                activation=None,
            )(x)
            if self.batch_norm:
                x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling1D(pool_size=self.pool_size)(x)
            if self.dropout_rate > 0:
                x = layers.SpatialDropout1D(self.dropout_rate / 2.0)(x)
            filters *= 2
        x = layers.Flatten()(x)
        x = layers.Dense(self.dense_units, activation="relu")(x)
        if self.dropout_rate > 0:
            x = layers.Dropout(self.dropout_rate)(x)
        outputs = layers.Dense(n_outputs, activation="linear")(x)
        model = models.Model(inputs=inputs, outputs=outputs)
        opt = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=opt, loss="mse", metrics=["mae"])
        return model

    def fit(self, X, y, **kwargs):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        n_samples, n_features = X.shape
        if self.input_length is None:
            self.input_length = n_features
        X_cnn = X.reshape(n_samples, self.input_length, 1)
        self._model = self._build_model(
            input_length=self.input_length,
            n_outputs=y.shape[1]
        )
        cb = []
        if self.patience and self.validation_split > 0:
            cb.append(
                callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True
                )
            )
        self._history = self._model.fit(
            X_cnn,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            verbose=self.verbose,
            callbacks=cb
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        if self.input_length is None:
            self.input_length = n_features
        X_cnn = X.reshape(n_samples, self.input_length, 1)
        pred = self._model.predict(X_cnn, verbose=0)
        return np.asarray(pred)

# ---------------------------------------------------------------------
# Model factory (includes all models)
# ---------------------------------------------------------------------
def make_regression_model(model_type="linear", random_state=42, **kwargs):
    model_type = model_type.lower()
    if model_type == "linear":
        return LinearRegression(**kwargs)
    if model_type == "pls":
        n_components = kwargs.pop("n_components", 2)
        return PLSRegression(n_components=n_components, **kwargs)
    if model_type == "svr":
        return SVR(**kwargs)
    if model_type == "rf":
        return RandomForestRegressor(random_state=random_state, **kwargs)
    if model_type == "mlp":
        return MLPRegressor(random_state=random_state, max_iter=kwargs.pop("max_iter", 500), **kwargs)
    if model_type == "xgb":
        if not _HAS_XGB:
            raise ImportError("XGBoost not installed. Install `xgboost` to use XGBRegressor.")
        return XGBRegressor(random_state=random_state, **kwargs)
    if model_type == "gpr":
        kernel = kwargs.pop("kernel", C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3)))
        return GaussianProcessRegressor(kernel=kernel, random_state=random_state, **kwargs)
    if model_type == "cnn":
        if not _HAS_TF:
            raise ImportError("TensorFlow / Keras not installed; cannot create CNN model.")
        # Forward all kwargs to wrapper (including validation_split)
        return CNNRegressorWrapper(random_state=random_state, **kwargs)
    # New tree‑based models
    if model_type == "decisiontree":
        return DecisionTreeRegressor(random_state=random_state, **kwargs)
    if model_type == "bagging":
        if 'base_estimator' not in kwargs:
            kwargs['base_estimator'] = DecisionTreeRegressor(random_state=random_state)
        return BaggingRegressor(random_state=random_state, **kwargs)
    if model_type == "adaboost":
        if 'base_estimator' not in kwargs:
            kwargs['base_estimator'] = DecisionTreeRegressor(max_depth=3, random_state=random_state)
        return AdaBoostRegressor(random_state=random_state, **kwargs)
    if model_type == "gradientboosting":
        return GradientBoostingRegressor(random_state=random_state, **kwargs)
    if model_type == "lightgbm":
        if not _HAS_LGBM:
            raise ImportError("LightGBM not installed. Install with `pip install lightgbm`.")
        return LGBMRegressor(random_state=random_state, **kwargs)
    if model_type == "catboost":
        if not _HAS_CATBOOST:
            raise ImportError("CatBoost not installed. Install with `pip install catboost`.")
        return CatBoostRegressor(random_state=random_state, verbose=0, **kwargs)
    raise ValueError(f"Unknown model_type: {model_type}")