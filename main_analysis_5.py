# main_analysis_5.py – final with selectable outlier detection methods

import os
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import random
from sklearn.cross_decomposition import PLSRegression
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2

from models_and_plots_5 import (
    make_regression_model,
    plot_pred_vs_true_with_prediction_interval,
    plot_residual_analysis,
    residual_normality_report,
    fit_pca,
    compute_T2_Q,
    plot_Q_vs_T2,
    plot_pca_scores_three_sets,
    plot_pls_press_vs_lv,
    plot_williams_plot,
)

# ---------- Preprocessing (unchanged) ----------


def snv_transform(X):
    X = np.asarray(X, dtype=float)
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    return (X - mean) / (std + 1e-12)


def savitzky_golay_transform(X, deriv=0, window=11, polyorder=3):
    X = np.asarray(X, dtype=float)
    if window % 2 == 0:
        window += 1
    return savgol_filter(X, window_length=window, polyorder=polyorder, deriv=deriv, axis=1, mode='interp')


def apply_transformation(X, transform_type, epsilon=1e-12, pca_components=None):
    if transform_type == "None":
        return X
    elif transform_type == "Log10":
        return np.log10(np.abs(X) + epsilon) * np.sign(X)
    elif transform_type == "1/X":
        return 1.0 / (X + epsilon)
    elif transform_type == "Square Root":
        return np.sqrt(np.abs(X)) * np.sign(X)
    elif transform_type == "PCA":
        if pca_components is None or pca_components <= 0:
            pca_components = min(X.shape[1], X.shape[0] - 1)
        pca = PCA(n_components=pca_components)
        return pca.fit_transform(X)
    else:
        raise ValueError(f"Unknown X transform: {transform_type}")


def apply_y_transform(y, transform_type, epsilon=1e-12):
    y = np.asarray(y, dtype=float)
    if transform_type == "None":
        return y, lambda x: x
    elif transform_type == "Log10":
        sign = np.sign(y)
        y_abs = np.abs(y)
        yt = sign * np.log10(y_abs + epsilon)

        def inv(yp):
            return sign * (10.0 ** np.abs(yp))
        return yt, inv
    elif transform_type == "1/X":
        yt = 1.0 / (y + epsilon)

        def inv(yp):
            return 1.0 / (yp + epsilon)
        return yt, inv
    elif transform_type == "Square Root":
        yt = np.sqrt(np.abs(y)) * np.sign(y)

        def inv(yp):
            return (yp ** 2) * np.sign(yp)
        return yt, inv
    else:
        raise ValueError(f"Unknown y transform: {transform_type}")

# ---------- Splitting methods (unchanged) ----------


def split_data(X, y, indices, test_size, val_size, split_method, random_state=42):
    np.random.seed(random_state)
    random.seed(random_state)
    n_samples = X.shape[0]
    if split_method == "Random":
        if val_size > 0:
            X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
                X, y, indices, test_size=test_size, random_state=random_state, shuffle=True
            )
            val_frac = val_size / (1.0 - test_size)
            X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
                X_temp, y_temp, idx_temp, test_size=val_frac, random_state=random_state, shuffle=True
            )
            return idx_train, idx_test, idx_val
        else:
            X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
                X, y, indices, test_size=test_size, random_state=random_state, shuffle=True
            )
            return idx_train, idx_test, None
    elif split_method == "Cluster (K-Means)":
        n_clusters = max(2, int(1 / test_size) + 1)
        n_clusters = min(n_clusters, n_samples)
        kmeans = KMeans(n_clusters=n_clusters,
                        random_state=random_state, n_init=10)
        clusters = kmeans.fit_predict(X)
        train_idx = []
        test_idx = []
        for c in range(n_clusters):
            cluster_indices = indices[clusters == c]
            if len(cluster_indices) == 0:
                continue
            n_test = max(1, int(len(cluster_indices) * test_size))
            test_chosen = np.random.choice(
                cluster_indices, size=n_test, replace=False)
            train_chosen = np.setdiff1d(cluster_indices, test_chosen)
            train_idx.extend(train_chosen)
            test_idx.extend(test_chosen)
        train_idx = np.array(train_idx)
        test_idx = np.array(test_idx)
        if val_size > 0:
            val_frac = val_size / (1.0 - test_size)
            train_idx, val_idx = train_test_split(
                train_idx, test_size=val_frac, random_state=random_state, shuffle=True)
            return train_idx, test_idx, val_idx
        else:
            return train_idx, test_idx, None
    elif split_method == "Kennard-Stone":
        X_array = np.asarray(X)
        n_train = int(n_samples * (1 - test_size))
        mean_center = np.mean(X_array, axis=0)
        dist_to_mean = np.linalg.norm(X_array - mean_center, axis=1)
        first_idx = np.argmax(dist_to_mean)
        selected = [first_idx]
        remaining = list(set(range(n_samples)) - set(selected))
        for _ in range(1, n_train):
            dist_matrix = cdist(X_array[remaining],
                                X_array[selected], metric='euclidean')
            min_dists = np.min(dist_matrix, axis=1)
            next_idx = remaining[np.argmax(min_dists)]
            selected.append(next_idx)
            remaining.remove(next_idx)
        train_idx = np.array(selected)
        test_idx = np.array(remaining)
        if val_size > 0:
            val_frac = val_size / (1.0 - test_size)
            train_idx, val_idx = train_test_split(
                train_idx, test_size=val_frac, random_state=random_state, shuffle=True)
            return train_idx, test_idx, val_idx
        else:
            return train_idx, test_idx, None
    elif split_method == "Systematic":
        pca = PCA(n_components=1)
        scores = pca.fit_transform(X).ravel()
        order = np.argsort(scores)
        step = int(1 / test_size)
        test_idx = order[::step]
        train_idx = np.setdiff1d(order, test_idx)
        if val_size > 0:
            val_frac = val_size / (1.0 - test_size)
            train_idx, val_idx = train_test_split(
                train_idx, test_size=val_frac, random_state=random_state, shuffle=True)
            return train_idx, test_idx, val_idx
        else:
            return train_idx, test_idx, None
    else:
        raise ValueError(f"Unknown split method: {split_method}")

# ---------- VIP scores (unchanged) ----------


def vip_scores(pls_model, X):
    t = pls_model.x_scores_
    w = pls_model.x_weights_
    q = pls_model.y_loadings_
    p, h = w.shape
    vips = np.zeros(p)
    s = np.diag(t.T @ t) @ (q.T @ q)
    total_s = np.sum(s)
    for j in range(p):
        weight = np.sum((w[j, :]**2) @ s) / total_s
        vips[j] = np.sqrt(p * weight)
    return vips

# ---------- Correlation fallback (unchanged) ----------


def correlation_fallback(X, y, n_features):
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    n_targets = y.shape[1]
    correlations = []
    for j in range(n_targets):
        corr = np.abs(np.corrcoef(X.T, y[:, j])[
                      :X.shape[1], X.shape[1]:]).ravel()
        correlations.append(corr)
    avg_corr = np.mean(correlations, axis=0)
    selected_idx = np.argsort(avg_corr)[-n_features:]
    print(
        f"Fallback: selected {len(selected_idx)} features based on correlation with target(s).")
    return selected_idx.astype(int)

# ---------- Variable selection (unchanged) ----------


def select_features(X_train, y_train, X_val, y_val, model_type, model_kwargs, method, n_features,
                    ga_generations=20, ga_population=20):
    n_original = X_train.shape[1]
    if method == "None":
        return np.arange(n_original, dtype=int)

    n_features = min(n_features, n_original)
    if n_features <= 0 or n_features >= n_original:
        print(f"Warning: n_features={n_features} invalid, using all features.")
        return np.arange(n_original, dtype=int)

    if method == "VIP (PLS only)":
        if model_type != "pls":
            print("VIP selection requires PLS model. Skipping.")
            return np.arange(n_original, dtype=int)
        n_comp = min(model_kwargs.get('n_components', 10),
                     X_train.shape[1], X_train.shape[0]-2)
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_train, y_train)
        vips = vip_scores(pls, X_train)
        selected_idx = np.argsort(vips)[-n_features:]
        print(f"VIP selected {len(selected_idx)} features.")
        return selected_idx.astype(int)

    if X_val is None:
        X_tr, X_val_temp, y_tr, y_val_temp = train_test_split(
            X_train, y_train, test_size=0.3, random_state=42)
    else:
        X_tr, y_tr = X_train, y_train
        X_val_temp, y_val_temp = X_val, y_val

    def evaluate_subset(indices):
        if isinstance(indices, np.ndarray) and indices.dtype == bool:
            X_tr_sel = X_tr[:, indices]
            X_val_sel = X_val_temp[:, indices]
        else:
            X_tr_sel = X_tr[:, indices]
            X_val_sel = X_val_temp[:, indices]
        local_kwargs = model_kwargs.copy()
        if model_type == "pls" and 'n_components' in local_kwargs:
            n_feat = X_tr_sel.shape[1]
            if n_feat > 0:
                local_kwargs['n_components'] = min(
                    local_kwargs['n_components'], n_feat)
        if model_type == "svr" and X_tr_sel.shape[1] < 5:
            local_kwargs['kernel'] = 'linear'
        try:
            model = make_regression_model(
                model_type, random_state=42, **local_kwargs)
            model.fit(X_tr_sel, y_tr)
            y_pred = model.predict(X_val_sel)
            rmse = np.sqrt(mean_squared_error(y_val_temp, y_pred))
            return rmse
        except Exception:
            return np.inf

    if method == "Genetic Algorithm":
        print("Running Genetic Algorithm feature selection...")
        pop_size = ga_population
        generations = ga_generations
        pop = []
        for _ in range(pop_size):
            ind = np.zeros(n_original, dtype=bool)
            chosen = np.random.choice(
                n_original, size=n_features, replace=False)
            ind[chosen] = True
            pop.append(ind)
        best_ind = None
        best_fitness = np.inf
        for gen in range(generations):
            fitness = [evaluate_subset(ind) for ind in pop]
            for i, fit in enumerate(fitness):
                if fit < best_fitness:
                    best_fitness = fit
                    best_ind = pop[i].copy()
            new_pop = []
            for _ in range(pop_size):
                a, b = np.random.choice(pop_size, size=2, replace=False)
                parent = pop[a] if fitness[a] < fitness[b] else pop[b]
                child = parent.copy()
                if np.random.rand() < 0.8:
                    partner = pop[np.random.randint(pop_size)]
                    crossover_point = np.random.randint(1, n_original)
                    child[crossover_point:] = partner[crossover_point:]
                if np.random.rand() < 0.1:
                    idx = np.random.randint(n_original)
                    child[idx] = not child[idx]
                if np.sum(child) < n_features:
                    add = np.random.choice(
                        np.where(~child)[0], size=n_features - np.sum(child), replace=False)
                    child[add] = True
                elif np.sum(child) > n_features:
                    remove = np.random.choice(np.where(child)[0], size=np.sum(
                        child) - n_features, replace=False)
                    child[remove] = False
                new_pop.append(child)
            pop = new_pop
            if (gen+1) % 5 == 0:
                print(
                    f"GA generation {gen+1}/{generations}, best RMSE = {best_fitness:.4f}")
        if best_ind is None:
            print("GA failed, using correlation fallback.")
            return correlation_fallback(X_tr, y_tr, n_features)
        selected_idx = np.where(best_ind)[0]
        print(
            f"GA selected {len(selected_idx)} features with validation RMSE = {best_fitness:.4f}")
        return selected_idx.astype(int)

    if method == "Stepwise Regression":
        print("Running Stepwise forward selection...")
        max_steps = min(n_features, 100)
        selected = []
        remaining = list(range(n_original))
        best_rmse = np.inf
        step = 0
        while step < max_steps and len(remaining) > 0:
            best_new = None
            best_new_rmse = np.inf
            for feat in remaining:
                current = selected + [feat]
                X_tr_sel = X_tr[:, current]
                X_val_sel = X_val_temp[:, current]
                local_kwargs = model_kwargs.copy()
                if model_type == "svr" and X_tr_sel.shape[1] < 5:
                    local_kwargs['kernel'] = 'linear'
                if model_type == "pls" and 'n_components' in local_kwargs:
                    n_feat = X_tr_sel.shape[1]
                    if n_feat > 0:
                        local_kwargs['n_components'] = min(
                            local_kwargs['n_components'], n_feat)
                try:
                    model = make_regression_model(
                        model_type, random_state=42, **local_kwargs)
                    model.fit(X_tr_sel, y_tr)
                    y_pred = model.predict(X_val_sel)
                    rmse = np.sqrt(mean_squared_error(y_val_temp, y_pred))
                    if rmse < best_new_rmse:
                        best_new_rmse = rmse
                        best_new = feat
                except Exception:
                    continue
            if best_new is None:
                print(
                    f"Stepwise stopped: no improving feature at step {step+1}")
                break
            selected.append(best_new)
            remaining.remove(best_new)
            print(
                f"Step {step+1}: added feature {best_new}, RMSE = {best_new_rmse:.4f}")
            if best_new_rmse >= best_rmse * 0.999:
                print("Stepwise stopped: RMSE improvement <0.1%")
                break
            best_rmse = best_new_rmse
            step += 1
        if not selected:
            print("Stepwise selected no features. Using correlation fallback.")
            return correlation_fallback(X_tr, y_tr, n_features)
        print(
            f"Stepwise selected {len(selected)} features, final RMSE = {best_rmse:.4f}")
        return np.array(selected, dtype=int)

    if method == "Ant Colony Optimization":
        print("Running Ant Colony Optimization...")
        n_ants = 10
        n_iter = 20
        pheromone = np.ones(n_original)
        best_fitness = np.inf
        best_solution = None
        for it in range(n_iter):
            solutions = []
            for _ in range(n_ants):
                probs = pheromone ** 2
                probs = probs / np.sum(probs)
                chosen = np.random.choice(
                    n_original, size=n_features, replace=False, p=probs)
                solutions.append(chosen)
            for sol in solutions:
                rmse = evaluate_subset(sol)
                if rmse < best_fitness:
                    best_fitness = rmse
                    best_solution = sol.copy()
            pheromone = pheromone * 0.5
            for sol in solutions:
                for f in sol:
                    pheromone[f] += 1.0 / (best_fitness + 1e-6)
            print(
                f"ACO iteration {it+1}/{n_iter}, best RMSE = {best_fitness:.4f}")
        if best_solution is None:
            print("ACO failed, using correlation fallback.")
            return correlation_fallback(X_tr, y_tr, n_features)
        print(
            f"ACO selected {len(best_solution)} features, best RMSE = {best_fitness:.4f}")
        return best_solution.astype(int)

    return np.arange(n_original, dtype=int)

# ---------- Save outlier info (selectable methods) ----------


def save_outliers_info(X_train, X_val, X_test, idx_train, idx_val, idx_test, output_dir,
                       h_tr, h_va, h_te,
                       std_res_tr, std_res_va, std_res_te,
                       cooks_tr, cooks_va, cooks_te,
                       mahal_tr, mahal_va, mahal_te, target_names,
                       outlier_method="All Combined"):
    n_total = len(h_tr) + (len(h_va) if h_va is not None else 0) + len(h_te)
    p = X_train.shape[1]
    h_threshold = 2.0 * (p + 1) / max(n_total, 1)
    res_threshold = 3.0
    cooks_threshold = 1.0
    mahal_threshold = chi2.ppf(0.975, df=p) if p > 0 else 1e12

    rows = []

    def flag_outlier(h, sr, ck, mah):
        flags = []
        if "Leverage+Residual" in outlier_method or outlier_method == "All Combined":
            if h > h_threshold or abs(sr) > res_threshold:
                flags.append(True)
        if "Cook's Distance" in outlier_method or outlier_method == "All Combined":
            if ck > cooks_threshold:
                flags.append(True)
        if "Mahalanobis" in outlier_method or outlier_method == "All Combined":
            if mah > mahal_threshold:
                flags.append(True)
        return any(flags)

    # Train
    for i, idx in enumerate(idx_train):
        h = h_tr[i]
        sr = std_res_tr[i]
        ck = cooks_tr[i]
        mah = mahal_tr[i]
        if flag_outlier(h, sr, ck, mah):
            rows.append({
                'sample_index': idx,
                'set': 'Train',
                'leverage': h,
                'standardized_residual': sr,
                'cooks_distance': ck,
                'mahalanobis': mah,
                'high_leverage': h > h_threshold,
                'large_residual': abs(sr) > res_threshold,
                'high_cooks': ck > cooks_threshold,
                'high_mahalanobis': mah > mahal_threshold
            })
    # Validation
    if idx_val is not None:
        for i, idx in enumerate(idx_val):
            h = h_va[i]
            sr = std_res_va[i]
            ck = cooks_va[i]
            mah = mahal_va[i]
            if flag_outlier(h, sr, ck, mah):
                rows.append({
                    'sample_index': idx,
                    'set': 'Validation',
                    'leverage': h,
                    'standardized_residual': sr,
                    'cooks_distance': ck,
                    'mahalanobis': mah,
                    'high_leverage': h > h_threshold,
                    'large_residual': abs(sr) > res_threshold,
                    'high_cooks': ck > cooks_threshold,
                    'high_mahalanobis': mah > mahal_threshold
                })
    # Test
    for i, idx in enumerate(idx_test):
        h = h_te[i]
        sr = std_res_te[i]
        ck = cooks_te[i]
        mah = mahal_te[i]
        if flag_outlier(h, sr, ck, mah):
            rows.append({
                'sample_index': idx,
                'set': 'Test',
                'leverage': h,
                'standardized_residual': sr,
                'cooks_distance': ck,
                'mahalanobis': mah,
                'high_leverage': h > h_threshold,
                'large_residual': abs(sr) > res_threshold,
                'high_cooks': ck > cooks_threshold,
                'high_mahalanobis': mah > mahal_threshold
            })
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(
            output_dir, "outliers_info.csv"), index=False)
    else:
        pd.DataFrame(columns=['sample_index', 'set', 'leverage', 'standardized_residual',
                              'cooks_distance', 'mahalanobis',
                              'high_leverage', 'large_residual', 'high_cooks', 'high_mahalanobis']).to_csv(
            os.path.join(output_dir, "outliers_info.csv"), index=False)

# ---------- Main run_analysis with outlier_method parameter ----------


def run_analysis(
    input_csv_path,
    output_dir,
    model_type="pls",
    target_columns=None,
    first_spectral_column=None,
    test_size=0.2,
    val_size=0.0,
    random_state=42,
    apply_snv=True,
    scale_X=True,
    scale_y=True,
    model_kwargs=None,
    x_transform="None",
    pca_components=10,
    y_transform="None",
    apply_savgol=False,
    savgol_deriv=0,
    savgol_window=11,
    savgol_polyorder=3,
    split_method="Random",
    var_selection_method="None",
    n_selected_features=50,
    ga_generations=20,
    ga_population=20,
    outlier_removal_indices=None,
    outlier_method="All Combined"   # new parameter
):
    if model_kwargs is None:
        model_kwargs = {}
    os.makedirs(output_dir, exist_ok=True)

    # Load data (unchanged)
    df = pd.read_csv(input_csv_path)
    if target_columns is None:
        raise ValueError("target_columns must be provided.")
    spectral_cols = [c for c in df.columns if re.match(r"^V\d+$", c)]
    if spectral_cols:
        print(f"Found {len(spectral_cols)} spectral columns.")
        X = df[spectral_cols].values
    else:
        if first_spectral_column is None:
            raise ValueError(
                "No spectral columns found and no first_spectral_column provided.")
        if first_spectral_column not in df.columns:
            raise ValueError(f"Column '{first_spectral_column}' not found.")
        start = df.columns.get_loc(first_spectral_column)
        X = df.iloc[:, start:].values
        print(f"Using columns from '{first_spectral_column}' onward.")
    y = df[target_columns].values
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # Outlier removal (before any processing)
    if outlier_removal_indices is not None and len(outlier_removal_indices) > 0:
        keep_mask = ~np.isin(np.arange(len(X)), outlier_removal_indices)
        X = X[keep_mask]
        y = y[keep_mask]
        print(f"Removed {len(outlier_removal_indices)} outlier samples.")
        if spectral_cols:
            spectral_df = df[spectral_cols].iloc[keep_mask]
        else:
            spectral_df = df.iloc[keep_mask, start:]
        target_df = df[target_columns].iloc[keep_mask]
        cleaned_df = pd.concat([spectral_df, target_df], axis=1)
        cleaned_df.to_csv(os.path.join(
            output_dir, "cleaned_data.csv"), index=False)
        print(
            f"Cleaned dataset saved to {os.path.join(output_dir, 'cleaned_data.csv')}")

    # Preprocessing
    if apply_savgol:
        X = savitzky_golay_transform(
            X, deriv=savgol_deriv, window=savgol_window, polyorder=savgol_polyorder)
    X = apply_transformation(X, x_transform, pca_components=pca_components)
    y, y_inv_func = apply_y_transform(y, y_transform)
    if apply_snv:
        X = snv_transform(X)

    # Split
    indices = np.arange(X.shape[0])
    train_idx, test_idx, val_idx = split_data(
        X, y, indices, test_size, val_size, split_method, random_state)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    if val_idx is not None:
        X_val, y_val = X[val_idx], y[val_idx]
    else:
        X_val, y_val = None, None

    # Scaling
    X_scaler = StandardScaler() if scale_X else None
    y_scaler = StandardScaler() if scale_y else None
    if X_scaler:
        X_train = X_scaler.fit_transform(X_train)
        X_test = X_scaler.transform(X_test)
        if X_val is not None:
            X_val = X_scaler.transform(X_val)
    if y_scaler:
        y_train = y_scaler.fit_transform(y_train)
        y_test = y_scaler.transform(y_test)
        if y_val is not None:
            y_val = y_scaler.transform(y_val)

    # Variable selection
    if var_selection_method != "None":
        if n_selected_features >= X_train.shape[1]:
            print(
                f"Warning: n_selected_features ({n_selected_features}) >= total features ({X_train.shape[1]}). Reducing to {X_train.shape[1]-1}.")
            n_selected_features = X_train.shape[1] - 1
        selected = select_features(
            X_train, y_train, X_val, y_val, model_type, model_kwargs,
            var_selection_method, n_selected_features,
            ga_generations, ga_population
        )
        X_train = X_train[:, selected]
        X_test = X_test[:, selected]
        if X_val is not None:
            X_val = X_val[:, selected]
        if spectral_cols:
            selected_cols = [spectral_cols[i] for i in selected]
        else:
            selected_cols = [f"Var_{i}" for i in selected]
        pd.Series(selected_cols).to_csv(os.path.join(
            output_dir, "selected_features.csv"), index=False, header=False)
        print(f"Variable selection kept {len(selected)} features.")

    # PCA score plot if validation exists
    if X_val is not None:
        plot_pca_scores_three_sets(
            X_train, X_val, X_test, output_dir, model_type)

    # Model fitting
    model = make_regression_model(
        model_type, random_state=random_state, **model_kwargs)
    multi_output = (y_train.shape[1] > 1)
    if model_type in ["svr", "gpr", "xgb"] and multi_output:
        models = []
        for j in range(y_train.shape[1]):
            sub_model = make_regression_model(
                model_type, random_state=random_state, **model_kwargs)
            sub_model.fit(X_train, y_train[:, j])
            models.append(sub_model)
    else:
        models = [model]
        if model_type == "cnn":
            model.fit(X_train, y_train, validation_data=(X_val, y_val))
        else:
            model.fit(X_train, y_train)

    def predict_wrapper(X_input):
        if len(models) == 1:
            yp = models[0].predict(X_input)
            if yp.ndim == 1 and y_train.shape[1] == 1:
                yp = yp.reshape(-1, 1)
            return yp
        preds = []
        for sub_model in models:
            p = sub_model.predict(X_input)
            preds.append(p.reshape(-1, 1))
        return np.hstack(preds)

    y_pred_train = predict_wrapper(X_train)
    y_pred_test = predict_wrapper(X_test)
    if X_val is not None:
        y_pred_val = predict_wrapper(X_val)
    else:
        y_pred_val = None

    # Inverse scaling and y transform
    if y_scaler:
        y_train_orig_scaled = y_scaler.inverse_transform(y_train)
        y_test_orig_scaled = y_scaler.inverse_transform(y_test)
        y_pred_train_scaled = y_scaler.inverse_transform(y_pred_train)
        y_pred_test_scaled = y_scaler.inverse_transform(y_pred_test)
        if y_pred_val is not None:
            y_val_orig_scaled = y_scaler.inverse_transform(y_val)
            y_pred_val_scaled = y_scaler.inverse_transform(y_pred_val)
        else:
            y_val_orig_scaled = y_pred_val_scaled = None
    else:
        y_train_orig_scaled = y_train
        y_test_orig_scaled = y_test
        y_pred_train_scaled = y_pred_train
        y_pred_test_scaled = y_pred_test
        if y_pred_val is not None:
            y_val_orig_scaled = y_val
            y_pred_val_scaled = y_pred_val
        else:
            y_val_orig_scaled = y_pred_val_scaled = None

    y_train_orig = y_inv_func(y_train_orig_scaled)
    y_test_orig = y_inv_func(y_test_orig_scaled)
    y_pred_train_orig = y_inv_func(y_pred_train_scaled)
    y_pred_test_orig = y_inv_func(y_pred_test_scaled)
    if y_pred_val_scaled is not None:
        y_val_orig = y_inv_func(y_val_orig_scaled)
        y_pred_val_orig = y_inv_func(y_pred_val_scaled)
    else:
        y_val_orig = y_pred_val_orig = None

    # ---------- Outlier detection (multiple criteria) ----------
    # Leverages
    X_all = X_train
    if X_val is not None:
        X_all = np.vstack([X_all, X_val])
    X_all = np.vstack([X_all, X_test])
    pca_lev = PCA(n_components=min(10, X_all.shape[1], X_all.shape[0]-1))
    X_all_pca = pca_lev.fit_transform(X_all)
    n_all = X_all_pca.shape[0]
    X_star = np.column_stack([np.ones(n_all), X_all_pca])
    H_all = X_star @ np.linalg.pinv(X_star.T @ X_star) @ X_star.T
    diagH = np.diag(H_all)

    n_tr = X_train.shape[0]
    n_va = X_val.shape[0] if X_val is not None else 0
    n_te = X_test.shape[0]
    h_tr = diagH[:n_tr]
    h_va = diagH[n_tr:n_tr+n_va] if n_va > 0 else np.array([])
    h_te = diagH[-n_te:]

    # Standardized residuals (max across targets)
    n_targets = y_train_orig.shape[1]
    s_resid_per_target = []
    for j in range(n_targets):
        resid_train_j = y_train_orig[:, j] - y_pred_train_orig[:, j]
        s_j = np.std(resid_train_j, ddof=1)
        if s_j == 0:
            s_j = 1e-12
        s_resid_per_target.append(s_j)

    def max_std_residual(y_true, y_pred, s_list):
        residuals = y_true - y_pred
        std_res = residuals / s_list
        return np.max(np.abs(std_res), axis=1)

    std_res_tr = max_std_residual(
        y_train_orig, y_pred_train_orig, s_resid_per_target)
    if X_val is not None:
        std_res_va = max_std_residual(
            y_val_orig, y_pred_val_orig, s_resid_per_target)
    else:
        std_res_va = np.array([])
    std_res_te = max_std_residual(
        y_test_orig, y_pred_test_orig, s_resid_per_target)

    # Cook's distance (using first target)
    resid_tr_1 = y_train_orig[:, 0] - y_pred_train_orig[:, 0]
    if X_val is not None:
        resid_va_1 = y_val_orig[:, 0] - y_pred_val_orig[:, 0]
    else:
        resid_va_1 = None
    resid_te_1 = y_test_orig[:, 0] - y_pred_test_orig[:, 0]
    p_feat = X_train.shape[1]
    s2 = s_resid_per_target[0]**2
    cooks_tr = (resid_tr_1**2 / (p_feat * s2)) * (h_tr / (1 - h_tr)**2)
    cooks_tr = np.nan_to_num(cooks_tr, nan=0.0, posinf=0.0)
    if X_val is not None:
        cooks_va = (resid_va_1**2 / (p_feat * s2)) * (h_va / (1 - h_va)**2)
        cooks_va = np.nan_to_num(cooks_va, nan=0.0, posinf=0.0)
    else:
        cooks_va = np.array([])
    cooks_te = (resid_te_1**2 / (p_feat * s2)) * (h_te / (1 - h_te)**2)
    cooks_te = np.nan_to_num(cooks_te, nan=0.0, posinf=0.0)

    # Mahalanobis distance
    mean_X = np.mean(X_train, axis=0)
    cov_X = np.cov(X_train.T)
    inv_cov = np.linalg.pinv(cov_X)
    mahal_tr = np.array([mahalanobis(x, mean_X, inv_cov) for x in X_train])
    if X_val is not None:
        mahal_va = np.array([mahalanobis(x, mean_X, inv_cov) for x in X_val])
    else:
        mahal_va = np.array([])
    mahal_te = np.array([mahalanobis(x, mean_X, inv_cov) for x in X_test])

    # Save outlier info with selected method
    save_outliers_info(X_train, X_val, X_test, train_idx, val_idx, test_idx, output_dir,
                       h_tr, h_va, h_te,
                       std_res_tr, std_res_va, std_res_te,
                       cooks_tr, cooks_va, cooks_te,
                       mahal_tr, mahal_va, mahal_te, target_columns,
                       outlier_method=outlier_method)

    # ---------- Plots and statistics (unchanged) ----------
    for t_idx, target_name in enumerate(target_columns):
        yt_train = y_train_orig[:, t_idx]
        yp_train = y_pred_train_orig[:, t_idx]
        yt_test = y_test_orig[:, t_idx]
        yp_test = y_pred_test_orig[:, t_idx]
        if y_val_orig is not None:
            yt_val = y_val_orig[:, t_idx]
            yp_val = y_pred_val_orig[:, t_idx]
        else:
            yt_val = yp_val = None
        # Williams plot
        if y_val_orig is not None:
            plot_williams_plot(X_train, yt_train, yp_train, train_idx,
                               X_val, yt_val, yp_val, val_idx,
                               X_test, yt_test, yp_test, test_idx,
                               output_dir, target_name, model_type)
        else:
            plot_williams_plot(X_train, yt_train, yp_train, train_idx,
                               None, None, None, None,
                               X_test, yt_test, yp_test, test_idx,
                               output_dir, target_name, model_type)

        per_target_sets = [("Train", yt_train, yp_train, train_idx)]
        if y_val_orig is not None:
            per_target_sets.append(("Validation", yt_val, yp_val, val_idx))
        per_target_sets.append(("Test", yt_test, yp_test, test_idx))

        for set_name, yt, yp, idxs in per_target_sets:
            save_path = os.path.join(
                output_dir, f"{set_name}_Actual_vs_Pred_{target_name}.png")
            plot_pred_vs_true_with_prediction_interval(yt, yp, set_name=set_name, target_name=target_name,
                                                       save_path=save_path, object_indices=idxs)
            residuals = yp - yt
            res_save_prefix = os.path.join(
                output_dir, f"{set_name}_{target_name}")
            plot_residual_analysis(
                residuals, set_name=set_name, target_name=target_name, save_prefix=res_save_prefix)

    # Statistics
    stats_rows = []
    normality_rows = []
    for t_idx, target_name in enumerate(target_columns):
        yt_train = y_train_orig[:, t_idx]
        yp_train = y_pred_train_orig[:, t_idx]
        yt_test = y_test_orig[:, t_idx]
        yp_test = y_pred_test_orig[:, t_idx]
        per_target_sets = [("Train", yt_train, yp_train, train_idx)]
        if y_val_orig is not None:
            yt_val = y_val_orig[:, t_idx]
            yp_val = y_pred_val_orig[:, t_idx]
            per_target_sets.append(("Validation", yt_val, yp_val, val_idx))
        per_target_sets.append(("Test", yt_test, yp_test, test_idx))
        for set_name, yt, yp, idxs in per_target_sets:
            residuals = yp - yt
            if len(yt) > 1:
                r2 = float(np.corrcoef(yt, yp)[0, 1] ** 2)
            else:
                r2 = np.nan
            rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
            mae = float(np.mean(np.abs(yp - yt)))
            stats_rows.append({"set": set_name, "target": target_name,
                              "R2": r2, "RMSE": rmse, "MAE": mae, "n": len(yt)})
            norm_res = residual_normality_report(residuals)
            norm_res.update({"set": set_name, "target": target_name, "n": len(residuals),
                             "residual_mean": float(np.mean(residuals)), "residual_std": float(np.std(residuals, ddof=1))})
            normality_rows.append(norm_res)

    pd.DataFrame(stats_rows).to_csv(os.path.join(
        output_dir, "regression_stats.csv"), index=False)
    pd.DataFrame(normality_rows).to_csv(os.path.join(
        output_dir, "residual_normality.csv"), index=False)

    # Hotelling T² vs Q
    pca_obj, _, _ = fit_pca(X_train, n_components=None)
    T2_train, Q_train, _ = compute_T2_Q(X_train, pca_obj)
    T2_test, Q_test, _ = compute_T2_Q(X_test, pca_obj)
    plot_Q_vs_T2(T2_train, Q_train, set_name="Train", save_path=os.path.join(
        output_dir, "Train_T2_vs_Q.png"), object_indices=train_idx)
    plot_Q_vs_T2(T2_test, Q_test, set_name="Test", save_path=os.path.join(
        output_dir, "Test_T2_vs_Q.png"), object_indices=test_idx)
    if X_val is not None:
        T2_val, Q_val, _ = compute_T2_Q(X_val, pca_obj)
        plot_Q_vs_T2(T2_val, Q_val, set_name="Validation", save_path=os.path.join(
            output_dir, "Validation_T2_vs_Q.png"), object_indices=val_idx)

    pca_info = pd.DataFrame({"component": np.arange(1, len(pca_obj.explained_variance_)+1),
                             "eigenvalue": pca_obj.explained_variance_,
                             "explained_variance_ratio": pca_obj.explained_variance_ratio_})
    pca_info.to_csv(os.path.join(output_dir, "pca_info.csv"), index=False)

    return {"stats": stats_rows, "normality": normality_rows, "pca": pca_obj}
