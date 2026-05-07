# gui_runner_5.py – final, complete, thread‑safe version

import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
from main_analysis_5 import run_analysis, snv_transform, savitzky_golay_transform, split_data, select_features
from models_and_plots_5 import make_regression_model
import shutil
import subprocess
import sys

# Suppress TensorFlow warnings (optional)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# ----------------------------------------------------------------------
# Outlier Manager Window
# ----------------------------------------------------------------------
class OutlierManager(tk.Toplevel):
    def __init__(self, parent, output_dir, original_params):
        super().__init__(parent)
        self.title("Outlier Manager – Remove Outlier Samples")
        self.geometry("800x600")
        self.output_dir = output_dir
        self.original_params = original_params
        self.parent = parent

        outlier_file = os.path.join(output_dir, "outliers_info.csv")
        if not os.path.exists(outlier_file):
            messagebox.showerror("Error", "Outlier information file not found.")
            self.destroy()
            return
        df = pd.read_csv(outlier_file)

        df['is_outlier'] = (df['high_leverage'] | df['large_residual'] |
                            df['high_cooks'] | df['high_mahalanobis'])
        grouped = df.groupby('sample_index').agg({
            'is_outlier': 'any',
            'set': 'first',
            'leverage': 'max',
            'standardized_residual': 'max',
            'cooks_distance': 'max',
            'mahalanobis': 'max'
        }).reset_index()
        self.outliers_df = grouped[grouped['is_outlier'] == True]
        if self.outliers_df.empty:
            messagebox.showinfo("No outliers", "No samples were flagged by any outlier detection method.")
            self.destroy()
            return

        frame = ttk.Frame(self, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text="Select outlier samples to remove (pre‑checked = flagged by any method):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W, pady=5)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="Select All", command=self.select_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Deselect All", command=self.deselect_all).pack(side=tk.LEFT, padx=5)

        canvas = tk.Canvas(frame, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.vars = []
        for _, row in self.outliers_df.iterrows():
            var = tk.BooleanVar(value=True)
            self.vars.append(var)
            text = (f"Index {int(row['sample_index']):3d} | {row['set']:10s} | "
                    f"Leverage={row['leverage']:.4f} | StdRes={row['standardized_residual']:6.2f} | "
                    f"Cook's={row['cooks_distance']:.4f} | Mahal={row['mahalanobis']:.2f}")
            cb = ttk.Checkbutton(scrollable_frame, text=text, variable=var)
            cb.pack(anchor=tk.W, padx=5, pady=2)

        action_frame = ttk.Frame(frame)
        action_frame.pack(fill=tk.X, pady=10)
        ttk.Button(action_frame, text="Remove Selected & Re-run", command=self.remove_and_rerun).pack(side=tk.LEFT, padx=5)
        ttk.Button(action_frame, text="Cancel", command=self.destroy).pack(side=tk.LEFT, padx=5)

    def select_all(self):
        for var in self.vars:
            var.set(True)

    def deselect_all(self):
        for var in self.vars:
            var.set(False)

    def remove_and_rerun(self):
        to_remove = []
        for i, var in enumerate(self.vars):
            if var.get():
                orig_idx = int(self.outliers_df.iloc[i]['sample_index'])
                to_remove.append(orig_idx)
        if not to_remove:
            messagebox.showinfo("No selection", "No samples selected for removal.")
            return
        if messagebox.askyesno("Confirm", f"Remove {len(to_remove)} sample(s)?\nThe analysis will restart with the same settings."):
            self.destroy()
            self.parent.re_run_with_outliers(to_remove)


# ----------------------------------------------------------------------
# Main GUI
# ----------------------------------------------------------------------
class AnalysisGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Spectral Regression Analysis GUI")
        self.geometry("1000x850")
        self.minsize(900, 750)

        # ---- basic variables ----
        self.input_csv_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.target_columns = tk.StringVar()
        self.first_spectral_column = tk.StringVar()

        self.model_type = tk.StringVar(value="pls")
        self.test_size = tk.DoubleVar(value=0.2)
        self.val_size = tk.DoubleVar(value=0.0)

        self.apply_snv = tk.BooleanVar(value=True)
        self.scale_X = tk.BooleanVar(value=True)
        self.scale_y = tk.BooleanVar(value=True)

        self.x_transform = tk.StringVar(value="None")
        self.pca_components = tk.IntVar(value=10)
        self.y_transform = tk.StringVar(value="None")

        self.apply_savgol = tk.BooleanVar(value=False)
        self.savgol_deriv = tk.IntVar(value=0)
        self.savgol_window = tk.IntVar(value=11)
        self.savgol_polyorder = tk.IntVar(value=3)

        self.clear_output = tk.BooleanVar(value=False)

        # ---- outlier detection method ----
        self.outlier_method = tk.StringVar(value="All Combined")
        self.outlier_methods = ["All Combined", "Leverage+Residual only", "Cook's Distance only", "Mahalanobis only"]

        # ---- splitting method ----
        self.split_method = tk.StringVar(value="Random")
        self.split_methods = ["Random", "Cluster (K-Means)", "Kennard-Stone", "Systematic"]

        # ---- variable selection ----
        self.var_selection = tk.StringVar(value="None")
        self.var_selection_methods = ["None", "VIP (PLS only)", "Genetic Algorithm", "Stepwise Regression", "Ant Colony Optimization"]
        self.n_selected_features = tk.IntVar(value=50)
        self.ga_generations = tk.IntVar(value=20)
        self.ga_population = tk.IntVar(value=20)

        # ---- hyperparameters (existing) ----
        self.pls_n_components = tk.IntVar(value=10)
        self.svr_kernel = tk.StringVar(value="rbf")
        self.svr_C = tk.DoubleVar(value=10.0)
        self.svr_epsilon = tk.DoubleVar(value=0.1)
        self.svr_gamma = tk.StringVar(value="scale")
        self.rf_n_estimators = tk.IntVar(value=300)
        self.rf_max_depth = tk.StringVar(value="None")
        self.mlp_hidden_layer_sizes = tk.StringVar(value="100,50")
        self.mlp_alpha = tk.DoubleVar(value=1e-4)
        self.xgb_n_estimators = tk.IntVar(value=300)
        self.xgb_learning_rate = tk.DoubleVar(value=0.05)
        self.xgb_max_depth = tk.IntVar(value=6)
        self.xgb_reg_lambda = tk.DoubleVar(value=1.0)
        self.xgb_subsample = tk.DoubleVar(value=0.8)
        self.xgb_colsample_bytree = tk.DoubleVar(value=0.8)
        self.gpr_alpha = tk.DoubleVar(value=1e-4)
        self.cnn_epochs = tk.IntVar(value=80)
        self.cnn_batch_size = tk.IntVar(value=32)
        self.cnn_validation_split = tk.DoubleVar(value=0.1)
        self.cnn_conv_layers = tk.IntVar(value=3)
        self.cnn_base_filters = tk.IntVar(value=32)
        self.cnn_kernel_size = tk.IntVar(value=7)
        self.cnn_dense_units = tk.IntVar(value=128)
        self.cnn_dropout_rate = tk.DoubleVar(value=0.2)
        self.cnn_learning_rate = tk.DoubleVar(value=1e-3)

        # ---- hyperparameters (new tree‑based) ----
        self.dt_max_depth = tk.IntVar(value=10)
        self.dt_min_samples_split = tk.IntVar(value=2)
        self.dt_min_samples_leaf = tk.IntVar(value=1)
        self.dt_max_features = tk.StringVar(value="auto")
        self.bagging_n_estimators = tk.IntVar(value=100)
        self.bagging_max_samples = tk.DoubleVar(value=1.0)
        self.bagging_max_features = tk.DoubleVar(value=1.0)
        self.adaboost_n_estimators = tk.IntVar(value=50)
        self.adaboost_learning_rate = tk.DoubleVar(value=1.0)
        self.adaboost_loss = tk.StringVar(value="linear")
        self.gb_n_estimators = tk.IntVar(value=100)
        self.gb_learning_rate = tk.DoubleVar(value=0.1)
        self.gb_max_depth = tk.IntVar(value=3)
        self.gb_min_samples_split = tk.IntVar(value=2)
        self.gb_min_samples_leaf = tk.IntVar(value=1)
        self.gb_subsample = tk.DoubleVar(value=1.0)
        self.lgbm_n_estimators = tk.IntVar(value=100)
        self.lgbm_learning_rate = tk.DoubleVar(value=0.1)
        self.lgbm_max_depth = tk.IntVar(value=-1)
        self.lgbm_num_leaves = tk.IntVar(value=31)
        self.lgbm_subsample = tk.DoubleVar(value=1.0)
        self.lgbm_colsample_bytree = tk.DoubleVar(value=1.0)
        self.catboost_n_estimators = tk.IntVar(value=500)
        self.catboost_learning_rate = tk.DoubleVar(value=0.03)
        self.catboost_depth = tk.IntVar(value=6)
        self.catboost_l2_leaf_reg = tk.DoubleVar(value=3.0)
        self.catboost_subsample = tk.DoubleVar(value=1.0)

        # ---- bounds for optimisation ----
        self.bounds = {}
        param_names = [
            'pls_n_components', 'svr_C', 'svr_epsilon', 'rf_n_estimators', 'mlp_alpha',
            'xgb_n_estimators', 'xgb_learning_rate', 'xgb_max_depth', 'xgb_reg_lambda',
            'xgb_subsample', 'xgb_colsample_bytree', 'gpr_alpha',
            'cnn_epochs', 'cnn_batch_size', 'cnn_validation_split', 'cnn_conv_layers',
            'cnn_base_filters', 'cnn_kernel_size', 'cnn_dense_units', 'cnn_dropout_rate', 'cnn_learning_rate',
            'dt_max_depth', 'dt_min_samples_split', 'dt_min_samples_leaf',
            'bagging_n_estimators', 'bagging_max_samples', 'bagging_max_features',
            'adaboost_n_estimators', 'adaboost_learning_rate',
            'gb_n_estimators', 'gb_learning_rate', 'gb_max_depth', 'gb_min_samples_split', 'gb_min_samples_leaf', 'gb_subsample',
            'lgbm_n_estimators', 'lgbm_learning_rate', 'lgbm_max_depth', 'lgbm_num_leaves', 'lgbm_subsample', 'lgbm_colsample_bytree',
            'catboost_n_estimators', 'catboost_learning_rate', 'catboost_depth', 'catboost_l2_leaf_reg', 'catboost_subsample'
        ]
        for p in param_names:
            self.bounds[p+'_min'] = tk.StringVar(value="")
            self.bounds[p+'_max'] = tk.StringVar(value="")

        # ---- control ----
        self.stop_optimization_flag = False
        self.last_params = None

        self._build_ui()

    # ----- UI helpers -----
    def _add_param_row(self, parent, text, var, param_name, is_int=False, width=8):
        frame = ttk.Frame(parent)
        ttk.Label(frame, text=text, width=26, anchor='e').pack(side=tk.LEFT, padx=(0,3))
        entry = ttk.Entry(frame, textvariable=var, width=width)
        entry.pack(side=tk.LEFT, padx=2)
        if param_name in self.bounds:
            min_entry = ttk.Entry(frame, textvariable=self.bounds[param_name+'_min'], width=6)
            min_entry.pack(side=tk.LEFT, padx=2)
            max_entry = ttk.Entry(frame, textvariable=self.bounds[param_name+'_max'], width=6)
            max_entry.pack(side=tk.LEFT, padx=2)
            ttk.Label(frame, text="(min/max)").pack(side=tk.LEFT, padx=2)
        return frame

    def _add_combobox(self, parent, text, var, values, width=12):
        frame = ttk.Frame(parent)
        ttk.Label(frame, text=text, width=26, anchor='e').pack(side=tk.LEFT, padx=(0,3))
        cb = ttk.Combobox(frame, textvariable=var, values=values, state="readonly", width=width)
        cb.pack(side=tk.LEFT)
        return frame

    def _add_text_entry(self, parent, text, var, width=12):
        frame = ttk.Frame(parent)
        ttk.Label(frame, text=text, width=26, anchor='e').pack(side=tk.LEFT, padx=(0,3))
        entry = ttk.Entry(frame, textvariable=var, width=width)
        entry.pack(side=tk.LEFT)
        return frame

    # ----- Build UI (tabs) -----
    def _build_ui(self):
        main_frame = ttk.Frame(self, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(0,5))

        # Tab 1: Data & Model
        tab_data = ttk.Frame(notebook, padding="5")
        notebook.add(tab_data, text="Data & Model")

        file_frame = ttk.LabelFrame(tab_data, text="Input/Output", padding="5")
        file_frame.pack(fill=tk.X, pady=(0,5))
        ttk.Label(file_frame, text="CSV File:").grid(row=0, column=0, sticky="e", padx=2, pady=2)
        ttk.Entry(file_frame, textvariable=self.input_csv_path, width=45).grid(row=0, column=1, padx=2, pady=2)
        ttk.Button(file_frame, text="Browse", command=self.browse_input_file).grid(row=0, column=2, padx=2)
        ttk.Button(file_frame, text="Detect Cols", command=self.detect_columns).grid(row=0, column=3, padx=2)
        ttk.Label(file_frame, text="Output Dir:").grid(row=1, column=0, sticky="e", padx=2, pady=2)
        ttk.Entry(file_frame, textvariable=self.output_dir, width=45).grid(row=1, column=1, padx=2, pady=2)
        ttk.Button(file_frame, text="Browse", command=self.browse_output_dir).grid(row=1, column=2, padx=2)
        ttk.Checkbutton(file_frame, text="Clear output before run", variable=self.clear_output).grid(row=2, column=0, columnspan=4, sticky="w", padx=5, pady=2)

        target_frame = ttk.LabelFrame(tab_data, text="Targets & Spectra", padding="5")
        target_frame.pack(fill=tk.X, pady=(0,5))
        ttk.Label(target_frame, text="Target column(s) (comma-sep):").grid(row=0, column=0, sticky="e", padx=2, pady=2)
        ttk.Entry(target_frame, textvariable=self.target_columns, width=50).grid(row=0, column=1, padx=2, pady=2, sticky="w")
        ttk.Label(target_frame, text="Detected spectral range:").grid(row=1, column=0, sticky="e", padx=2, pady=2)
        self.spectral_label = ttk.Label(target_frame, text="Not detected", foreground="gray")
        self.spectral_label.grid(row=1, column=1, sticky="w", padx=2, pady=2)

        model_frame = ttk.LabelFrame(tab_data, text="Model & Split", padding="5")
        model_frame.pack(fill=tk.X)
        ttk.Label(model_frame, text="Model type:").grid(row=0, column=0, sticky="e", padx=2, pady=2)
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_type,
                                   values=["linear","pls","svr","rf","mlp","xgb","gpr","cnn",
                                           "decisiontree","bagging","adaboost","gradientboosting","lightgbm","catboost"],
                                   state="readonly", width=14)
        model_combo.grid(row=0, column=1, sticky="w", padx=2, pady=2)
        model_combo.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Label(model_frame, text="Split method:").grid(row=0, column=2, sticky="e", padx=2, pady=2)
        split_combo = ttk.Combobox(model_frame, textvariable=self.split_method,
                                   values=self.split_methods, state="readonly", width=14)
        split_combo.grid(row=0, column=3, sticky="w", padx=2, pady=2)

        ttk.Label(model_frame, text="Test size:").grid(row=1, column=0, sticky="e", padx=2, pady=2)
        ttk.Entry(model_frame, textvariable=self.test_size, width=5).grid(row=1, column=1, padx=2)
        self.val_label = ttk.Label(model_frame, text="Validation size:")
        self.val_label.grid(row=1, column=2, sticky="e", padx=2, pady=2)
        self.val_entry = ttk.Entry(model_frame, textvariable=self.val_size, width=5, state="disabled")
        self.val_entry.grid(row=1, column=3, padx=2)
        self.cnn_val_note = ttk.Label(model_frame, text="(only CNN)", foreground="gray")
        self.cnn_val_note.grid(row=1, column=4, sticky="w", padx=2)
        self.cnn_val_note.grid_remove()

        # Outlier method dropdown
        outlier_frame = ttk.Frame(model_frame)
        outlier_frame.grid(row=2, column=0, columnspan=4, pady=2)
        ttk.Label(outlier_frame, text="Outlier detection method:").pack(side=tk.LEFT, padx=5)
        outlier_combo = ttk.Combobox(outlier_frame, textvariable=self.outlier_method,
                                     values=self.outlier_methods, state="readonly", width=18)
        outlier_combo.pack(side=tk.LEFT, padx=5)

        # Optimisation buttons
        opt_frame = ttk.Frame(model_frame)
        opt_frame.grid(row=3, column=0, columnspan=4, pady=5)
        self.optimize_btn = ttk.Button(opt_frame, text="Optimize Hyperparameters", command=self.start_optimization)
        self.optimize_btn.pack(side=tk.LEFT, padx=5)
        self.stop_opt_btn = ttk.Button(opt_frame, text="Stop Optimization", command=self.stop_optimization, state="disabled")
        self.stop_opt_btn.pack(side=tk.LEFT, padx=5)

        # Tab 2: Preprocessing & Transforms
        tab_preproc = ttk.Frame(notebook, padding="5")
        notebook.add(tab_preproc, text="Preproc/Transforms")
        basic_prep = ttk.LabelFrame(tab_preproc, text="Basic", padding="5")
        basic_prep.pack(fill=tk.X, pady=(0,5))
        ttk.Checkbutton(basic_prep, text="SNV", variable=self.apply_snv).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(basic_prep, text="Scale X", variable=self.scale_X).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(basic_prep, text="Scale y", variable=self.scale_y).pack(side=tk.LEFT, padx=5)

        sg_frame = ttk.LabelFrame(tab_preproc, text="Savitzky-Golay", padding="5")
        sg_frame.pack(fill=tk.X, pady=(0,5))
        ttk.Checkbutton(sg_frame, text="Apply", variable=self.apply_savgol).pack(side=tk.LEFT, padx=5)
        ttk.Label(sg_frame, text="Deriv:").pack(side=tk.LEFT)
        deriv_combo = ttk.Combobox(sg_frame, textvariable=self.savgol_deriv, values=[0,1,2], state="readonly", width=3)
        deriv_combo.pack(side=tk.LEFT, padx=2)
        ttk.Label(sg_frame, text="Window:").pack(side=tk.LEFT)
        ttk.Entry(sg_frame, textvariable=self.savgol_window, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Label(sg_frame, text="Order:").pack(side=tk.LEFT)
        ttk.Entry(sg_frame, textvariable=self.savgol_polyorder, width=4).pack(side=tk.LEFT, padx=2)

        x_trans_frame = ttk.LabelFrame(tab_preproc, text="X Transform", padding="5")
        x_trans_frame.pack(fill=tk.X, pady=(0,5))
        ttk.Label(x_trans_frame, text="Method:").pack(side=tk.LEFT)
        x_trans_combo = ttk.Combobox(x_trans_frame, textvariable=self.x_transform,
                                     values=["None","Log10","1/X","Square Root","PCA"],
                                     state="readonly", width=10)
        x_trans_combo.pack(side=tk.LEFT, padx=5)
        x_trans_combo.bind("<<ComboboxSelected>>", self._on_x_transform_change)
        self.pca_comp_label = ttk.Label(x_trans_frame, text="PCA comps:")
        self.pca_comp_label.pack(side=tk.LEFT)
        self.pca_comp_entry = ttk.Entry(x_trans_frame, textvariable=self.pca_components, width=5)
        self.pca_comp_entry.pack(side=tk.LEFT)
        self.pca_comp_label.pack_forget()
        self.pca_comp_entry.pack_forget()

        y_trans_frame = ttk.LabelFrame(tab_preproc, text="y Transform", padding="5")
        y_trans_frame.pack(fill=tk.X)
        ttk.Label(y_trans_frame, text="Method:").pack(side=tk.LEFT)
        y_trans_combo = ttk.Combobox(y_trans_frame, textvariable=self.y_transform,
                                     values=["None","Log10","1/X","Square Root"],
                                     state="readonly", width=10)
        y_trans_combo.pack(side=tk.LEFT, padx=5)

        # Tab 3: Feature Selection
        tab_varsel = ttk.Frame(notebook, padding="5")
        notebook.add(tab_varsel, text="Feature Selection")
        varsel_frame = ttk.LabelFrame(tab_varsel, text="Variable Selection", padding="5")
        varsel_frame.pack(fill=tk.X, pady=(0,5))
        ttk.Label(varsel_frame, text="Method:").grid(row=0, column=0, sticky="e", padx=5, pady=5)
        vs_combo = ttk.Combobox(varsel_frame, textvariable=self.var_selection,
                                values=self.var_selection_methods, state="readonly", width=18)
        vs_combo.grid(row=0, column=1, sticky="w", padx=5, pady=5)
        vs_combo.bind("<<ComboboxSelected>>", self._on_varsel_change)
        self.n_feat_label = ttk.Label(varsel_frame, text="Number of features to keep:")
        self.n_feat_label.grid(row=0, column=2, sticky="e", padx=5, pady=5)
        self.n_feat_entry = ttk.Entry(varsel_frame, textvariable=self.n_selected_features, width=6)
        self.n_feat_entry.grid(row=0, column=3, sticky="w", padx=5, pady=5)
        self.ga_gen_label = ttk.Label(varsel_frame, text="GA generations:")
        self.ga_gen_label.grid(row=1, column=0, sticky="e", padx=5, pady=5)
        self.ga_gen_entry = ttk.Entry(varsel_frame, textvariable=self.ga_generations, width=6)
        self.ga_gen_entry.grid(row=1, column=1, sticky="w", padx=5, pady=5)
        self.ga_pop_label = ttk.Label(varsel_frame, text="GA population:")
        self.ga_pop_label.grid(row=1, column=2, sticky="e", padx=5, pady=5)
        self.ga_pop_entry = ttk.Entry(varsel_frame, textvariable=self.ga_population, width=6)
        self.ga_pop_entry.grid(row=1, column=3, sticky="w", padx=5, pady=5)
        self.ga_gen_label.grid_remove()
        self.ga_gen_entry.grid_remove()
        self.ga_pop_label.grid_remove()
        self.ga_pop_entry.grid_remove()

        # Tab 4: Hyperparameters (scrollable)
        tab_hparams = ttk.Frame(notebook, padding="5")
        notebook.add(tab_hparams, text="Hyperparameters")
        canvas = tk.Canvas(tab_hparams, borderwidth=0, highlightthickness=0)
        v_scroll = ttk.Scrollbar(tab_hparams, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=v_scroll.set)
        v_scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.hyper_container = ttk.Frame(canvas)
        canvas.create_window((0,0), window=self.hyper_container, anchor="nw")
        def _on_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        self.hyper_container.bind("<Configure>", _on_configure)
        def _on_canvas_resize(event):
            canvas.itemconfig(1, width=event.width)
        canvas.bind("<Configure>", _on_canvas_resize)
        self.hyper_frame = ttk.LabelFrame(self.hyper_container, text="Model Hyperparameters", padding="5")
        self.hyper_frame.pack(fill="both", expand=True, padx=5, pady=5)

        # Create all hyperparameter frames
        self._create_pls_frame()
        self._create_svr_frame()
        self._create_rf_frame()
        self._create_mlp_frame()
        self._create_xgb_frame()
        self._create_gpr_frame()
        self._create_cnn_frame()
        self._create_decisiontree_frame()
        self._create_bagging_frame()
        self._create_adaboost_frame()
        self._create_gradientboosting_frame()
        self._create_lightgbm_frame()
        self._create_catboost_frame()

        self._update_hyperparam_frames()
        self._on_model_change()
        self._on_varsel_change()
        self._on_x_transform_change()

        run_button = ttk.Button(main_frame, text="▶ Run Analysis", command=self.run_analysis_clicked)
        run_button.pack(pady=3)

        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ----- Hyperparameter frames -----
    def _create_pls_frame(self):
        self.pls_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.pls_frame, "PLS components:", self.pls_n_components, 'pls_n_components', is_int=True).pack(fill=tk.X, pady=1)

    def _create_svr_frame(self):
        self.svr_frame = ttk.Frame(self.hyper_frame)
        self._add_combobox(self.svr_frame, "Kernel:", self.svr_kernel, ["linear","rbf","poly","sigmoid"]).pack(fill=tk.X, pady=1)
        self._add_param_row(self.svr_frame, "C:", self.svr_C, 'svr_C', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.svr_frame, "epsilon:", self.svr_epsilon, 'svr_epsilon', is_int=False).pack(fill=tk.X, pady=1)
        self._add_combobox(self.svr_frame, "gamma:", self.svr_gamma, ["scale","auto","0.001","0.01","0.1","1"]).pack(fill=tk.X, pady=1)

    def _create_rf_frame(self):
        self.rf_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.rf_frame, "n_estimators:", self.rf_n_estimators, 'rf_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_text_entry(self.rf_frame, "max_depth (None/int):", self.rf_max_depth).pack(fill=tk.X, pady=1)

    def _create_mlp_frame(self):
        self.mlp_frame = ttk.Frame(self.hyper_frame)
        self._add_text_entry(self.mlp_frame, "hidden_layer_sizes:", self.mlp_hidden_layer_sizes).pack(fill=tk.X, pady=1)
        self._add_param_row(self.mlp_frame, "alpha (log):", self.mlp_alpha, 'mlp_alpha', is_int=False).pack(fill=tk.X, pady=1)

    def _create_xgb_frame(self):
        self.xgb_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.xgb_frame, "n_estimators:", self.xgb_n_estimators, 'xgb_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.xgb_frame, "learning_rate:", self.xgb_learning_rate, 'xgb_learning_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.xgb_frame, "max_depth:", self.xgb_max_depth, 'xgb_max_depth', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.xgb_frame, "reg_lambda (L2):", self.xgb_reg_lambda, 'xgb_reg_lambda', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.xgb_frame, "subsample:", self.xgb_subsample, 'xgb_subsample', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.xgb_frame, "colsample_bytree:", self.xgb_colsample_bytree, 'xgb_colsample_bytree', is_int=False).pack(fill=tk.X, pady=1)

    def _create_gpr_frame(self):
        self.gpr_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.gpr_frame, "alpha (noise):", self.gpr_alpha, 'gpr_alpha', is_int=False).pack(fill=tk.X, pady=1)

    def _create_cnn_frame(self):
        self.cnn_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.cnn_frame, "epochs:", self.cnn_epochs, 'cnn_epochs', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "batch_size:", self.cnn_batch_size, 'cnn_batch_size', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "val_split:", self.cnn_validation_split, 'cnn_validation_split', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "conv_layers:", self.cnn_conv_layers, 'cnn_conv_layers', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "base_filters:", self.cnn_base_filters, 'cnn_base_filters', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "kernel_size:", self.cnn_kernel_size, 'cnn_kernel_size', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "dense_units:", self.cnn_dense_units, 'cnn_dense_units', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "dropout_rate:", self.cnn_dropout_rate, 'cnn_dropout_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.cnn_frame, "learning_rate:", self.cnn_learning_rate, 'cnn_learning_rate', is_int=False).pack(fill=tk.X, pady=1)

    def _create_decisiontree_frame(self):
        self.decisiontree_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.decisiontree_frame, "max_depth (0=no limit):", self.dt_max_depth, 'dt_max_depth', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.decisiontree_frame, "min_samples_split:", self.dt_min_samples_split, 'dt_min_samples_split', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.decisiontree_frame, "min_samples_leaf:", self.dt_min_samples_leaf, 'dt_min_samples_leaf', is_int=True).pack(fill=tk.X, pady=1)
        self._add_combobox(self.decisiontree_frame, "max_features:", self.dt_max_features, ["auto","sqrt","log2",None]).pack(fill=tk.X, pady=1)

    def _create_bagging_frame(self):
        self.bagging_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.bagging_frame, "n_estimators:", self.bagging_n_estimators, 'bagging_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.bagging_frame, "max_samples (fraction):", self.bagging_max_samples, 'bagging_max_samples', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.bagging_frame, "max_features (fraction):", self.bagging_max_features, 'bagging_max_features', is_int=False).pack(fill=tk.X, pady=1)

    def _create_adaboost_frame(self):
        self.adaboost_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.adaboost_frame, "n_estimators:", self.adaboost_n_estimators, 'adaboost_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.adaboost_frame, "learning_rate:", self.adaboost_learning_rate, 'adaboost_learning_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_combobox(self.adaboost_frame, "loss:", self.adaboost_loss, ["linear","square","exponential"]).pack(fill=tk.X, pady=1)

    def _create_gradientboosting_frame(self):
        self.gradientboosting_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.gradientboosting_frame, "n_estimators:", self.gb_n_estimators, 'gb_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.gradientboosting_frame, "learning_rate:", self.gb_learning_rate, 'gb_learning_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.gradientboosting_frame, "max_depth:", self.gb_max_depth, 'gb_max_depth', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.gradientboosting_frame, "min_samples_split:", self.gb_min_samples_split, 'gb_min_samples_split', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.gradientboosting_frame, "min_samples_leaf:", self.gb_min_samples_leaf, 'gb_min_samples_leaf', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.gradientboosting_frame, "subsample:", self.gb_subsample, 'gb_subsample', is_int=False).pack(fill=tk.X, pady=1)

    def _create_lightgbm_frame(self):
        self.lightgbm_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.lightgbm_frame, "n_estimators:", self.lgbm_n_estimators, 'lgbm_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.lightgbm_frame, "learning_rate:", self.lgbm_learning_rate, 'lgbm_learning_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.lightgbm_frame, "max_depth (-1=no limit):", self.lgbm_max_depth, 'lgbm_max_depth', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.lightgbm_frame, "num_leaves:", self.lgbm_num_leaves, 'lgbm_num_leaves', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.lightgbm_frame, "subsample:", self.lgbm_subsample, 'lgbm_subsample', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.lightgbm_frame, "colsample_bytree:", self.lgbm_colsample_bytree, 'lgbm_colsample_bytree', is_int=False).pack(fill=tk.X, pady=1)

    def _create_catboost_frame(self):
        self.catboost_frame = ttk.Frame(self.hyper_frame)
        self._add_param_row(self.catboost_frame, "n_estimators:", self.catboost_n_estimators, 'catboost_n_estimators', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.catboost_frame, "learning_rate:", self.catboost_learning_rate, 'catboost_learning_rate', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.catboost_frame, "depth:", self.catboost_depth, 'catboost_depth', is_int=True).pack(fill=tk.X, pady=1)
        self._add_param_row(self.catboost_frame, "l2_leaf_reg:", self.catboost_l2_leaf_reg, 'catboost_l2_leaf_reg', is_int=False).pack(fill=tk.X, pady=1)
        self._add_param_row(self.catboost_frame, "subsample:", self.catboost_subsample, 'catboost_subsample', is_int=False).pack(fill=tk.X, pady=1)

    def _update_hyperparam_frames(self):
        all_frames = [self.pls_frame, self.svr_frame, self.rf_frame, self.mlp_frame,
                      self.xgb_frame, self.gpr_frame, self.cnn_frame,
                      self.decisiontree_frame, self.bagging_frame, self.adaboost_frame,
                      self.gradientboosting_frame, self.lightgbm_frame, self.catboost_frame]
        for f in all_frames:
            if f: f.pack_forget()
        mt = self.model_type.get().lower()
        mapping = {
            "pls": self.pls_frame, "svr": self.svr_frame, "rf": self.rf_frame,
            "mlp": self.mlp_frame, "xgb": self.xgb_frame, "gpr": self.gpr_frame,
            "cnn": self.cnn_frame, "decisiontree": self.decisiontree_frame,
            "bagging": self.bagging_frame, "adaboost": self.adaboost_frame,
            "gradientboosting": self.gradientboosting_frame, "lightgbm": self.lightgbm_frame,
            "catboost": self.catboost_frame
        }
        if mt in mapping:
            mapping[mt].pack(fill=tk.X, padx=5, pady=5)

    # ----- Event handlers -----
    def _on_varsel_change(self, event=None):
        method = self.var_selection.get()
        if method == "Genetic Algorithm":
            self.ga_gen_label.grid()
            self.ga_gen_entry.grid()
            self.ga_pop_label.grid()
            self.ga_pop_entry.grid()
        else:
            self.ga_gen_label.grid_remove()
            self.ga_gen_entry.grid_remove()
            self.ga_pop_label.grid_remove()
            self.ga_pop_entry.grid_remove()

    def _on_model_change(self, event=None):
        self._update_hyperparam_frames()
        mt = self.model_type.get().lower()
        if mt == "cnn":
            self.val_entry.config(state="normal")
            self.val_label.config(foreground="black")
            self.cnn_val_note.grid()
            self.optimize_btn.config(state="normal")
        else:
            self.val_entry.config(state="disabled")
            self.val_label.config(foreground="gray")
            self.val_size.set(0.0)
            self.cnn_val_note.grid_remove()
            self.optimize_btn.config(state="normal")

    def _on_x_transform_change(self, event=None):
        if self.x_transform.get() == "PCA":
            self.pca_comp_label.pack(side=tk.LEFT)
            self.pca_comp_entry.pack(side=tk.LEFT)
        else:
            self.pca_comp_label.pack_forget()
            self.pca_comp_entry.pack_forget()

    # ----- Column detection -----
    def detect_columns(self):
        csv_path = self.input_csv_path.get().strip()
        if not csv_path or not os.path.isfile(csv_path):
            messagebox.showerror("Error", "Please select a valid CSV file first.")
            return
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to read CSV:\n{e}")
            return
        spectral_cols = [c for c in df.columns if re.match(r"^V\d+$", c)]
        if spectral_cols:
            first_spectral = spectral_cols[0]
            self.first_spectral_column.set(first_spectral)
            self.spectral_label.config(text=f"{first_spectral}...{spectral_cols[-1]} ({len(spectral_cols)})", foreground="green")
        else:
            self.first_spectral_column.set("")
            self.spectral_label.config(text="No V1,V2,... found", foreground="red")
            messagebox.showwarning("Warning", "No spectral columns matching pattern 'V1', 'V2', ... found.")
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        candidate_targets = [c for c in numeric_cols if c not in spectral_cols]
        if candidate_targets:
            self.target_columns.set(", ".join(candidate_targets))
            messagebox.showinfo("Detection complete", f"Found {len(spectral_cols)} spectral columns.\nTarget columns set to: {', '.join(candidate_targets)}")
        else:
            self.target_columns.set("")
            messagebox.showwarning("Warning", "No numeric non-spectral columns found. Please specify target columns manually.")

    # ----- File operations -----
    def browse_input_file(self):
        file_path = filedialog.askopenfilename(title="Select input CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if file_path:
            self.input_csv_path.set(file_path)

    def browse_output_dir(self):
        dir_path = filedialog.askdirectory(title="Select output directory")
        if dir_path:
            self.output_dir.set(dir_path)

    def clear_output_folder(self, folder_path):
        if not os.path.exists(folder_path):
            return
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)

    def open_output_folder(self, folder_path):
        if not os.path.exists(folder_path):
            messagebox.showerror("Error", f"Folder does not exist:\n{folder_path}")
            return
        if sys.platform == 'win32':
            os.startfile(folder_path)
        elif sys.platform == 'darwin':
            subprocess.run(['open', folder_path])
        else:
            subprocess.run(['xdg-open', folder_path])

    # ----- Optimisation (main thread) -----
    def start_optimization(self):
        if self.stop_optimization_flag:
            self.stop_optimization_flag = False
        self.stop_opt_btn.config(state="normal")
        self.optimize_btn.config(state="disabled", text="Optimizing...")
        self.status_var.set("Optimizing hyperparameters... This may take several minutes.")
        # Run directly in main thread (with progress window)
        self._run_optimization()

    def stop_optimization(self):
        self.stop_optimization_flag = True
        self.status_var.set("Stopping optimisation... (will finish current iteration)")

    def _reset_optimize_btn(self):
        self.optimize_btn.config(state="normal", text="Optimize Hyperparameters")
        self.stop_opt_btn.config(state="disabled")
        self.stop_optimization_flag = False

    def _run_optimization(self):
        csv_path = self.input_csv_path.get().strip()
        target_cols_str = self.target_columns.get().strip()
        model_type = self.model_type.get().lower()
        test_size = float(self.test_size.get())
        split_method = self.split_method.get()
        val_size = float(self.val_size.get())
        if model_type != "cnn":
            val_size = 0.0

        if not csv_path or not os.path.isfile(csv_path):
            self.after(0, lambda: messagebox.showerror("Error", "Please select a valid CSV file."))
            self._reset_optimize_btn()
            return
        if not target_cols_str:
            self.after(0, lambda: messagebox.showerror("Error", "Please specify target column(s)."))
            self._reset_optimize_btn()
            return
        target_columns = [c.strip() for c in target_cols_str.split(",") if c.strip()]

        progress_win = tk.Toplevel(self)
        progress_win.title("Optimization Progress")
        progress_win.geometry("400x120")
        progress_win.transient(self)
        progress_win.grab_set()
        ttk.Label(progress_win, text="Optimizing hyperparameters...\nThis may take several minutes.").pack(pady=10)
        prog_bar = ttk.Progressbar(progress_win, mode='determinate', length=300)
        prog_bar.pack(pady=5)
        status_label = ttk.Label(progress_win, text="Starting...")
        status_label.pack(pady=5)

        try:
            df = pd.read_csv(csv_path)
            spectral_cols = [c for c in df.columns if re.match(r"^V\d+$", c)]
            if not spectral_cols:
                raise ValueError("No spectral columns found.")
            X = df[spectral_cols].values
            y = df[target_columns].values
            if y.ndim == 1:
                y = y.reshape(-1,1)

            if self.apply_savgol.get():
                X = savitzky_golay_transform(X, deriv=self.savgol_deriv.get(),
                                             window=self.savgol_window.get(), polyorder=self.savgol_polyorder.get())
            X = self._apply_x_transform(X)
            y, _ = self._apply_y_transform(y)
            if self.apply_snv.get():
                X = snv_transform(X)

            indices = np.arange(X.shape[0])
            train_idx, test_idx, val_idx = split_data(X, y, indices, test_size, val_size, split_method, random_state=42)
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            if val_idx is not None:
                X_val, y_val = X[val_idx], y[val_idx]
            else:
                X_val, y_val = None, None

            if self.scale_X.get():
                scalerX = StandardScaler()
                X_train = scalerX.fit_transform(X_train)
                X_test = scalerX.transform(X_test)
                if X_val is not None:
                    X_val = scalerX.transform(X_val)
            if self.scale_y.get():
                scalerY = StandardScaler()
                y_train = scalerY.fit_transform(y_train)
                y_test = scalerY.transform(y_test)
                if y_val is not None:
                    y_val = scalerY.transform(y_val)

            if self.var_selection.get() != "None":
                selected = select_features(
                    X_train, y_train, X_val, y_val, model_type, {},
                    self.var_selection.get(), self.n_selected_features.get(),
                    self.ga_generations.get(), self.ga_population.get()
                )
                X_train = X_train[:, selected]
                X_test = X_test[:, selected]
                if X_val is not None:
                    X_val = X_val[:, selected]

            param_grid = self._build_param_grid(model_type)
            if not param_grid:
                self.after(0, lambda: messagebox.showerror("Error", f"No parameter grid defined for {model_type}"))
                self._reset_optimize_btn()
                return

            if model_type in ["bagging","adaboost","gradientboosting","lightgbm","catboost"]:
                n_iter = 12
            elif model_type == "cnn":
                n_iter = 15
            else:
                n_iter = 30

            param_list = list(ParameterSampler(param_grid, n_iter=n_iter, random_state=42))
            best_params = None
            best_score = float('inf')
            total = len(param_list)

            prog_bar['maximum'] = total
            for i, params in enumerate(param_list):
                if self.stop_optimization_flag:
                    status_label.config(text="Stopped by user.")
                    break
                self.status_var.set(f"Optimizing: iteration {i+1}/{total} - {params}")
                status_label.config(text=f"Iteration {i+1}/{total}")
                prog_bar['value'] = i+1
                progress_win.update()

                try:
                    if model_type == "pls" and 'n_components' in params:
                        max_comp = min(X_train.shape[1], X_train.shape[0]-2)
                        if params['n_components'] > max_comp:
                            params['n_components'] = max_comp

                    if model_type in ["svr","gpr","xgb"] and y_train.shape[1] > 1:
                        preds = []
                        for j in range(y_train.shape[1]):
                            m = make_regression_model(model_type, random_state=42, **params)
                            m.fit(X_train, y_train[:, j])
                            preds.append(m.predict(X_test))
                        y_pred = np.column_stack(preds)
                    else:
                        model = make_regression_model(model_type, random_state=42, **params)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        if y_pred.ndim == 1 and y_train.shape[1] == 1:
                            y_pred = y_pred.reshape(-1,1)

                    rmse_per_target = [np.sqrt(mean_squared_error(y_test[:,j], y_pred[:,j])) for j in range(y_test.shape[1])]
                    worst_rmse = max(rmse_per_target)
                    if worst_rmse < best_score:
                        best_score = worst_rmse
                        best_params = params
                except Exception as e:
                    print(f"Params {params} failed: {e}")
                    continue

            progress_win.destroy()

            if best_params is None:
                self.after(0, lambda: messagebox.showerror("Optimization", "No valid parameter combination found."))
                self._reset_optimize_btn()
                return

            msg = (f"Optimization completed.\nBest worst-case RMSE = {best_score:.4f}\n"
                   f"Best parameters: {best_params}\n\nThese parameters have been applied to the GUI.")
            self.after(0, lambda: messagebox.showinfo("Optimization complete", msg))
            self.after(0, lambda: self.status_var.set(f"Optimization done. Best RMSE = {best_score:.4f}"))
            self.after(0, lambda: self._update_gui_with_best_params(model_type, best_params))

        except Exception as e:
            progress_win.destroy()
            self.after(0, lambda: messagebox.showerror("Optimization error", str(e)))
        finally:
            self._reset_optimize_btn()

    def _build_param_grid(self, model_type):
        param_grid = {}
        def get_range(pname, dmin, dmax):
            min_str = self.bounds[pname+'_min'].get().strip()
            max_str = self.bounds[pname+'_max'].get().strip()
            minv = float(min_str) if min_str else dmin
            maxv = float(max_str) if max_str else dmax
            return minv, maxv
        def gen_list(mn, mx, is_int=False, log=False, num=8):
            if is_int:
                return np.linspace(int(mn), int(mx), num=num, dtype=int).tolist()
            else:
                if log and mn>0 and mx>0:
                    return np.logspace(np.log10(mn), np.log10(mx), num=num).tolist()
                else:
                    return np.linspace(mn, mx, num=num).tolist()
        if model_type == "pls":
            mn, mx = get_range('pls_n_components', 2, 20)
            param_grid['n_components'] = gen_list(mn, mx, is_int=True, num=10)
        elif model_type == "svr":
            mn, mx = get_range('svr_C', 0.1, 100)
            param_grid['C'] = gen_list(mn, mx, log=True, num=6)
            mn, mx = get_range('svr_epsilon', 0.01, 0.2)
            param_grid['epsilon'] = gen_list(mn, mx, num=5)
            param_grid['gamma'] = ['scale','auto',0.001,0.01,0.1,1]
            param_grid['kernel'] = ['rbf','poly']
        elif model_type == "rf":
            mn, mx = get_range('rf_n_estimators', 100, 500)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=6)
            param_grid['max_depth'] = [None,10,20,30]
            param_grid['min_samples_split'] = [2,5,10]
            param_grid['min_samples_leaf'] = [1,2,4]
        elif model_type == "mlp":
            mn, mx = get_range('mlp_alpha', 1e-6, 0.1)
            param_grid['alpha'] = gen_list(mn, mx, log=True, num=6)
            param_grid['hidden_layer_sizes'] = [(50,),(100,),(50,50),(100,50),(100,100)]
            param_grid['learning_rate_init'] = [0.001,0.01,0.1]
            param_grid['activation'] = ['relu','tanh']
        elif model_type == "xgb":
            mn, mx = get_range('xgb_n_estimators', 100, 300)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=5)
            mn, mx = get_range('xgb_learning_rate', 0.01, 0.3)
            param_grid['learning_rate'] = gen_list(mn, mx, log=True, num=5)
            mn, mx = get_range('xgb_max_depth', 3, 9)
            param_grid['max_depth'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('xgb_reg_lambda', 0, 10)
            param_grid['reg_lambda'] = gen_list(mn, mx, num=5)
            mn, mx = get_range('xgb_subsample', 0.7, 1.0)
            param_grid['subsample'] = gen_list(mn, mx, num=4)
            mn, mx = get_range('xgb_colsample_bytree', 0.7, 1.0)
            param_grid['colsample_bytree'] = gen_list(mn, mx, num=4)
        elif model_type == "gpr":
            mn, mx = get_range('gpr_alpha', 1e-6, 1e-2)
            param_grid['alpha'] = gen_list(mn, mx, log=True, num=6)
        elif model_type == "cnn":
            mn, mx = get_range('cnn_epochs', 30, 100)
            param_grid['epochs'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('cnn_batch_size', 16, 64)
            param_grid['batch_size'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('cnn_conv_layers', 1, 3)
            param_grid['conv_layers'] = gen_list(mn, mx, is_int=True, num=3)
            mn, mx = get_range('cnn_base_filters', 16, 64)
            param_grid['base_filters'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('cnn_kernel_size', 3, 7)
            param_grid['kernel_size'] = gen_list(mn, mx, is_int=True, num=3)
            mn, mx = get_range('cnn_dense_units', 64, 256)
            param_grid['dense_units'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('cnn_dropout_rate', 0, 0.5)
            param_grid['dropout_rate'] = gen_list(mn, mx, num=4)
            mn, mx = get_range('cnn_learning_rate', 1e-4, 1e-2)
            param_grid['learning_rate'] = gen_list(mn, mx, log=True, num=5)
        elif model_type == "decisiontree":
            mn, mx = get_range('dt_max_depth', 1, 20)
            param_grid['max_depth'] = [None] + gen_list(mn, mx, is_int=True, num=5)
            mn, mx = get_range('dt_min_samples_split', 2, 20)
            param_grid['min_samples_split'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('dt_min_samples_leaf', 1, 20)
            param_grid['min_samples_leaf'] = gen_list(mn, mx, is_int=True, num=4)
            param_grid['max_features'] = ['auto','sqrt','log2',None]
        elif model_type == "bagging":
            mn, mx = get_range('bagging_n_estimators', 50, 150)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=5)
            param_grid['max_samples'] = [0.7,0.9,1.0]
            param_grid['max_features'] = [0.7,0.9,1.0]
        elif model_type == "adaboost":
            mn, mx = get_range('adaboost_n_estimators', 50, 150)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=5)
            mn, mx = get_range('adaboost_learning_rate', 0.5, 1.5)
            param_grid['learning_rate'] = gen_list(mn, mx, num=4)
            param_grid['loss'] = ['linear']
        elif model_type == "gradientboosting":
            mn, mx = get_range('gb_n_estimators', 100, 200)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('gb_learning_rate', 0.05, 0.2)
            param_grid['learning_rate'] = gen_list(mn, mx, num=4)
            mn, mx = get_range('gb_max_depth', 3, 6)
            param_grid['max_depth'] = gen_list(mn, mx, is_int=True, num=3)
            param_grid['min_samples_split'] = [2,5]
            param_grid['min_samples_leaf'] = [1,2]
            param_grid['subsample'] = [0.8,1.0]
        elif model_type == "lightgbm":
            mn, mx = get_range('lgbm_n_estimators', 100, 200)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('lgbm_learning_rate', 0.05, 0.2)
            param_grid['learning_rate'] = gen_list(mn, mx, num=4)
            param_grid['max_depth'] = [5,7,9]
            mn, mx = get_range('lgbm_num_leaves', 15, 50)
            param_grid['num_leaves'] = gen_list(mn, mx, is_int=True, num=4)
            param_grid['subsample'] = [0.8,1.0]
            param_grid['colsample_bytree'] = [0.8,1.0]
        elif model_type == "catboost":
            mn, mx = get_range('catboost_n_estimators', 200, 400)
            param_grid['n_estimators'] = gen_list(mn, mx, is_int=True, num=4)
            mn, mx = get_range('catboost_learning_rate', 0.03, 0.1)
            param_grid['learning_rate'] = gen_list(mn, mx, num=4)
            param_grid['depth'] = [4,6,8]
            param_grid['l2_leaf_reg'] = [1,3,5]
            param_grid['subsample'] = [0.8,1.0]
        else:
            return None
        return param_grid

    def _update_gui_with_best_params(self, model_type, best_params):
        if model_type == "pls" and 'n_components' in best_params:
            self.pls_n_components.set(best_params['n_components'])
        elif model_type == "svr":
            if 'C' in best_params: self.svr_C.set(best_params['C'])
            if 'epsilon' in best_params: self.svr_epsilon.set(best_params['epsilon'])
            if 'gamma' in best_params: self.svr_gamma.set(str(best_params['gamma']))
            if 'kernel' in best_params: self.svr_kernel.set(best_params['kernel'])
        elif model_type == "rf":
            if 'n_estimators' in best_params: self.rf_n_estimators.set(best_params['n_estimators'])
            if 'max_depth' in best_params:
                val = best_params['max_depth']
                self.rf_max_depth.set("None" if val is None else str(val))
        elif model_type == "mlp":
            if 'hidden_layer_sizes' in best_params:
                hls = best_params['hidden_layer_sizes']
                self.mlp_hidden_layer_sizes.set(",".join(str(x) for x in hls))
            if 'alpha' in best_params: self.mlp_alpha.set(best_params['alpha'])
        elif model_type == "xgb":
            if 'n_estimators' in best_params: self.xgb_n_estimators.set(best_params['n_estimators'])
            if 'learning_rate' in best_params: self.xgb_learning_rate.set(best_params['learning_rate'])
            if 'max_depth' in best_params: self.xgb_max_depth.set(best_params['max_depth'])
            if 'reg_lambda' in best_params: self.xgb_reg_lambda.set(best_params['reg_lambda'])
            if 'subsample' in best_params: self.xgb_subsample.set(best_params['subsample'])
            if 'colsample_bytree' in best_params: self.xgb_colsample_bytree.set(best_params['colsample_bytree'])
        elif model_type == "gpr" and 'alpha' in best_params:
            self.gpr_alpha.set(best_params['alpha'])
        elif model_type == "cnn":
            if 'epochs' in best_params: self.cnn_epochs.set(best_params['epochs'])
            if 'batch_size' in best_params: self.cnn_batch_size.set(best_params['batch_size'])
            if 'conv_layers' in best_params: self.cnn_conv_layers.set(best_params['conv_layers'])
            if 'base_filters' in best_params: self.cnn_base_filters.set(best_params['base_filters'])
            if 'kernel_size' in best_params: self.cnn_kernel_size.set(best_params['kernel_size'])
            if 'dense_units' in best_params: self.cnn_dense_units.set(best_params['dense_units'])
            if 'dropout_rate' in best_params: self.cnn_dropout_rate.set(best_params['dropout_rate'])
            if 'learning_rate' in best_params: self.cnn_learning_rate.set(best_params['learning_rate'])
        elif model_type == "decisiontree":
            if 'max_depth' in best_params: self.dt_max_depth.set(best_params['max_depth'] if best_params['max_depth'] else 0)
            if 'min_samples_split' in best_params: self.dt_min_samples_split.set(best_params['min_samples_split'])
            if 'min_samples_leaf' in best_params: self.dt_min_samples_leaf.set(best_params['min_samples_leaf'])
            if 'max_features' in best_params: self.dt_max_features.set(best_params['max_features'] if best_params['max_features'] else "None")
        elif model_type == "bagging":
            if 'n_estimators' in best_params: self.bagging_n_estimators.set(best_params['n_estimators'])
            if 'max_samples' in best_params: self.bagging_max_samples.set(best_params['max_samples'])
            if 'max_features' in best_params: self.bagging_max_features.set(best_params['max_features'])
        elif model_type == "adaboost":
            if 'n_estimators' in best_params: self.adaboost_n_estimators.set(best_params['n_estimators'])
            if 'learning_rate' in best_params: self.adaboost_learning_rate.set(best_params['learning_rate'])
            if 'loss' in best_params: self.adaboost_loss.set(best_params['loss'])
        elif model_type == "gradientboosting":
            if 'n_estimators' in best_params: self.gb_n_estimators.set(best_params['n_estimators'])
            if 'learning_rate' in best_params: self.gb_learning_rate.set(best_params['learning_rate'])
            if 'max_depth' in best_params: self.gb_max_depth.set(best_params['max_depth'])
            if 'min_samples_split' in best_params: self.gb_min_samples_split.set(best_params['min_samples_split'])
            if 'min_samples_leaf' in best_params: self.gb_min_samples_leaf.set(best_params['min_samples_leaf'])
            if 'subsample' in best_params: self.gb_subsample.set(best_params['subsample'])
        elif model_type == "lightgbm":
            if 'n_estimators' in best_params: self.lgbm_n_estimators.set(best_params['n_estimators'])
            if 'learning_rate' in best_params: self.lgbm_learning_rate.set(best_params['learning_rate'])
            if 'max_depth' in best_params: self.lgbm_max_depth.set(best_params['max_depth'])
            if 'num_leaves' in best_params: self.lgbm_num_leaves.set(best_params['num_leaves'])
            if 'subsample' in best_params: self.lgbm_subsample.set(best_params['subsample'])
            if 'colsample_bytree' in best_params: self.lgbm_colsample_bytree.set(best_params['colsample_bytree'])
        elif model_type == "catboost":
            if 'n_estimators' in best_params: self.catboost_n_estimators.set(best_params['n_estimators'])
            if 'learning_rate' in best_params: self.catboost_learning_rate.set(best_params['learning_rate'])
            if 'depth' in best_params: self.catboost_depth.set(best_params['depth'])
            if 'l2_leaf_reg' in best_params: self.catboost_l2_leaf_reg.set(best_params['l2_leaf_reg'])
            if 'subsample' in best_params: self.catboost_subsample.set(best_params['subsample'])

    # ----- Apply transforms (unchanged) -----
    def _apply_x_transform(self, X):
        trans = self.x_transform.get()
        eps = 1e-12
        if trans == "None":
            return X
        elif trans == "Log10":
            return np.log10(np.abs(X) + eps) * np.sign(X)
        elif trans == "1/X":
            return 1.0 / (X + eps)
        elif trans == "Square Root":
            return np.sqrt(np.abs(X)) * np.sign(X)
        elif trans == "PCA":
            n_comp = self.pca_components.get()
            if n_comp <= 0 or n_comp >= min(X.shape):
                n_comp = min(X.shape[1], X.shape[0]-1)
            pca = PCA(n_components=n_comp)
            return pca.fit_transform(X)
        return X

    def _apply_y_transform(self, y):
        trans = self.y_transform.get()
        eps = 1e-12
        if trans == "None":
            return y, lambda x: x
        elif trans == "Log10":
            sign = np.sign(y)
            y_abs = np.abs(y)
            yt = sign * np.log10(y_abs + eps)
            def inv(yp):
                return sign * (10.0 ** np.abs(yp))
            return yt, inv
        elif trans == "1/X":
            yt = 1.0 / (y + eps)
            def inv(yp):
                return 1.0 / (yp + eps)
            return yt, inv
        elif trans == "Square Root":
            yt = np.sqrt(np.abs(y)) * np.sign(y)
            def inv(yp):
                return (yp ** 2) * np.sign(yp)
            return yt, inv
        return y, lambda x: x

    # ----- Run analysis (main) -----
    def run_analysis_clicked(self):
        input_csv = self.input_csv_path.get().strip()
        output_dir = self.output_dir.get().strip()
        target_cols_str = self.target_columns.get().strip()
        model_type = self.model_type.get().strip().lower()

        if not input_csv or not os.path.isfile(input_csv):
            messagebox.showerror("Error", "Please select a valid input CSV file.")
            return
        if not output_dir:
            messagebox.showerror("Error", "Please select an output directory.")
            return
        if not target_cols_str:
            messagebox.showerror("Error", "Please specify target column(s).")
            return

        if self.clear_output.get():
            try:
                self.clear_output_folder(output_dir)
            except Exception as e:
                messagebox.showerror("Error", f"Could not clear output folder:\n{e}")
                return

        first_spectral_col = self.first_spectral_column.get().strip()
        try:
            test_size = float(self.test_size.get())
            val_size = float(self.val_size.get())
        except ValueError:
            messagebox.showerror("Error", "Test/Validation sizes must be numeric.")
            return

        if model_type == "cnn":
            if val_size <= 0 or val_size >= 0.5:
                messagebox.showerror("Error", "For CNN, validation size must be >0 and <0.5 (e.g., 0.2).")
                return
            if test_size <= 0 or test_size >= 0.5:
                messagebox.showerror("Error", "Test size must be >0 and <0.5.")
                return
            if test_size + val_size >= 0.9:
                messagebox.showerror("Error", "Test + Validation size should not exceed 0.9.")
                return
        else:
            val_size = 0.0
            if test_size <= 0 or test_size >= 0.5:
                messagebox.showerror("Error", "Test size must be >0 and <0.5.")
                return

        target_columns = [c.strip() for c in target_cols_str.split(",") if c.strip()]

        # Build model_kwargs
        model_kwargs = {}
        mt = model_type
        if mt == "pls":
            model_kwargs["n_components"] = int(self.pls_n_components.get())
        elif mt == "svr":
            model_kwargs["kernel"] = self.svr_kernel.get()
            model_kwargs["C"] = float(self.svr_C.get())
            model_kwargs["epsilon"] = float(self.svr_epsilon.get())
            model_kwargs["gamma"] = self.svr_gamma.get()
        elif mt == "rf":
            model_kwargs["n_estimators"] = int(self.rf_n_estimators.get())
            max_depth_str = self.rf_max_depth.get().strip()
            if max_depth_str.lower() == "none" or max_depth_str == "":
                model_kwargs["max_depth"] = None
            else:
                model_kwargs["max_depth"] = int(max_depth_str)
        elif mt == "mlp":
            hls_str = self.mlp_hidden_layer_sizes.get().strip()
            hls = tuple(int(x) for x in hls_str.split(",") if x.strip())
            model_kwargs["hidden_layer_sizes"] = hls
            model_kwargs["alpha"] = float(self.mlp_alpha.get())
        elif mt == "xgb":
            model_kwargs["n_estimators"] = int(self.xgb_n_estimators.get())
            model_kwargs["learning_rate"] = float(self.xgb_learning_rate.get())
            model_kwargs["max_depth"] = int(self.xgb_max_depth.get())
            model_kwargs["reg_lambda"] = float(self.xgb_reg_lambda.get())
            model_kwargs["subsample"] = float(self.xgb_subsample.get())
            model_kwargs["colsample_bytree"] = float(self.xgb_colsample_bytree.get())
        elif mt == "gpr":
            model_kwargs["alpha"] = float(self.gpr_alpha.get())
        elif mt == "cnn":
            model_kwargs.update({
                "epochs": int(self.cnn_epochs.get()),
                "batch_size": int(self.cnn_batch_size.get()),
                "validation_split": float(self.cnn_validation_split.get()),
                "conv_layers": int(self.cnn_conv_layers.get()),
                "base_filters": int(self.cnn_base_filters.get()),
                "kernel_size": int(self.cnn_kernel_size.get()),
                "dense_units": int(self.cnn_dense_units.get()),
                "dropout_rate": float(self.cnn_dropout_rate.get()),
                "learning_rate": float(self.cnn_learning_rate.get()),
                "patience": 8,
                "verbose": 1,
            })
        elif mt == "decisiontree":
            model_kwargs["max_depth"] = self.dt_max_depth.get() if self.dt_max_depth.get() > 0 else None
            model_kwargs["min_samples_split"] = int(self.dt_min_samples_split.get())
            model_kwargs["min_samples_leaf"] = int(self.dt_min_samples_leaf.get())
            model_kwargs["max_features"] = self.dt_max_features.get() if self.dt_max_features.get() != "None" else None
        elif mt == "bagging":
            model_kwargs["n_estimators"] = int(self.bagging_n_estimators.get())
            model_kwargs["max_samples"] = float(self.bagging_max_samples.get())
            model_kwargs["max_features"] = float(self.bagging_max_features.get())
        elif mt == "adaboost":
            model_kwargs["n_estimators"] = int(self.adaboost_n_estimators.get())
            model_kwargs["learning_rate"] = float(self.adaboost_learning_rate.get())
            model_kwargs["loss"] = self.adaboost_loss.get()
        elif mt == "gradientboosting":
            model_kwargs["n_estimators"] = int(self.gb_n_estimators.get())
            model_kwargs["learning_rate"] = float(self.gb_learning_rate.get())
            model_kwargs["max_depth"] = int(self.gb_max_depth.get())
            model_kwargs["min_samples_split"] = int(self.gb_min_samples_split.get())
            model_kwargs["min_samples_leaf"] = int(self.gb_min_samples_leaf.get())
            model_kwargs["subsample"] = float(self.gb_subsample.get())
        elif mt == "lightgbm":
            model_kwargs["n_estimators"] = int(self.lgbm_n_estimators.get())
            model_kwargs["learning_rate"] = float(self.lgbm_learning_rate.get())
            model_kwargs["max_depth"] = int(self.lgbm_max_depth.get()) if self.lgbm_max_depth.get() != -1 else -1
            model_kwargs["num_leaves"] = int(self.lgbm_num_leaves.get())
            model_kwargs["subsample"] = float(self.lgbm_subsample.get())
            model_kwargs["colsample_bytree"] = float(self.lgbm_colsample_bytree.get())
        elif mt == "catboost":
            model_kwargs["n_estimators"] = int(self.catboost_n_estimators.get())
            model_kwargs["learning_rate"] = float(self.catboost_learning_rate.get())
            model_kwargs["depth"] = int(self.catboost_depth.get())
            model_kwargs["l2_leaf_reg"] = float(self.catboost_l2_leaf_reg.get())
            model_kwargs["subsample"] = float(self.catboost_subsample.get())

        self.last_params = {
            'input_csv_path': input_csv,
            'output_dir': output_dir,
            'model_type': model_type,
            'target_columns': target_columns,
            'first_spectral_column': first_spectral_col,
            'test_size': test_size,
            'val_size': val_size,
            'apply_snv': self.apply_snv.get(),
            'scale_X': self.scale_X.get(),
            'scale_y': self.scale_y.get(),
            'model_kwargs': model_kwargs,
            'x_transform': self.x_transform.get(),
            'pca_components': self.pca_components.get(),
            'y_transform': self.y_transform.get(),
            'apply_savgol': self.apply_savgol.get(),
            'savgol_deriv': self.savgol_deriv.get(),
            'savgol_window': self.savgol_window.get(),
            'savgol_polyorder': self.savgol_polyorder.get(),
            'split_method': self.split_method.get(),
            'var_selection_method': self.var_selection.get(),
            'n_selected_features': self.n_selected_features.get(),
            'ga_generations': self.ga_generations.get(),
            'ga_population': self.ga_population.get(),
            'outlier_method': self.outlier_method.get()
        }

        try:
            run_analysis(**self.last_params)
            messagebox.showinfo("Success", "Analysis completed. Check the output directory.")
            if messagebox.askyesno("Open Folder", "Do you want to open the output folder now?"):
                self.open_output_folder(output_dir)
            if messagebox.askyesno("Outlier Management", "Do you want to view and remove outliers based on the Williams plot?"):
                self.open_outlier_manager()
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed:\n{e}")

    # ----- Outlier management -----
    def open_outlier_manager(self):
        if self.last_params is None:
            messagebox.showwarning("No analysis", "Please run an analysis first.")
            return
        output_dir = self.last_params.get('output_dir')
        outlier_file = os.path.join(output_dir, "outliers_info.csv")
        if not os.path.exists(outlier_file):
            messagebox.showinfo("No outliers", "Outlier information file not found.")
            return
        df_out = pd.read_csv(outlier_file)
        has_outliers = False
        for col in ['high_leverage', 'large_residual', 'high_cooks', 'high_mahalanobis']:
            if col in df_out.columns and df_out[col].any():
                has_outliers = True
                break
        if not has_outliers:
            messagebox.showinfo("No outliers", "No samples were flagged by any outlier detection method.")
            return
        OutlierManager(self, output_dir, self.last_params)

    def re_run_with_outliers(self, outlier_indices):
        if self.last_params is None:
            messagebox.showerror("Error", "No previous analysis parameters found.")
            return
        params = self.last_params.copy()
        params['outlier_removal_indices'] = outlier_indices

        progress = tk.Toplevel(self)
        progress.title("Processing")
        progress.geometry("400x100")
        progress.transient(self)
        progress.grab_set()
        tk.Label(progress, text="Re‑running analysis without selected outliers...\nPlease wait.").pack(padx=20, pady=20)
        progress.update()

        try:
            self.status_var.set("Re‑running analysis without selected outliers...")
            run_analysis(**params)
            messagebox.showinfo("Success", "Re‑run completed without selected outliers.")
            self.status_var.set("Ready")
            self.open_outlier_manager()
        except Exception as e:
            messagebox.showerror("Error", f"Re‑run failed:\n{e}")
            self.status_var.set("Error")
        finally:
            progress.destroy()

if __name__ == "__main__":
    app = AnalysisGUI()
    app.mainloop()