import tkinter as tk
from tkinter import ttk, messagebox
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import joblib
import json  # Added from Code 2
import numpy as np
import threading
import sys
import time  # Added from Code 2

# ======================================================================
# 1. Define Model Architecture (From Code 2 - more flexible)
# ======================================================================
class PINN(nn.Module):
    def __init__(self, input_dim, hidden_dims, n_reg_outputs, n_classes, dropout_rate):
        super(PINN, self).__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate)) # Dropout rate from config
            prev_dim = hidden_dim
        
        self.backbone = nn.Sequential(*layers)
        self.regression_head = nn.Linear(prev_dim, n_reg_outputs)
        self.classification_head = nn.Linear(prev_dim, n_classes)

    def forward(self, x):
        shared_output = self.backbone(x)
        reg_output = self.regression_head(shared_output)
        class_output = self.classification_head(shared_output)
        return reg_output, class_output

# ======================================================================
# 2. Global Artifacts & Config (From Code 2)
# ======================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Globals to be loaded ---
model = None
scaler_X = None
scaler_y_reg = None
feature_names = []
regression_target_names = []
n_classes = 0

# --- Feature Name Definitions (from Code 2) ---
WIDTH_NAMES = ['W12(um)', 'W34(um)', 'W58(um)', 'W6(um)', 'W7(um)']
TEMP_NAME = 'Temperature(°)'
# Constants as defined in the notebook (from Code 2)
CONST_NAMES = ['Idc(uA)', 'Length(um)', 'CC(pF)', 'CL(pF)']

# --- Indices to be found during loading ---
width_indices = []
temp_index = -1
const_indices = []

# ======================================================================
# 3. Load Models and Scalers (From Code 2)
# ======================================================================
def load_artifacts():
    """Loads all necessary files to run the app."""
    global model, scaler_X, scaler_y_reg, feature_names, regression_target_names
    global n_classes, width_indices, temp_index, const_indices
    
    try:
        # 1. Load config
        with open('model_config.json', 'r') as f:
            config = json.load(f)
        
        best_params = config['best_params']
        feature_names = config['features']
        regression_target_names = config['targets']
        n_classes = config['n_classes']
        
        # 2. Find feature indices
        width_indices = [feature_names.index(name) for name in WIDTH_NAMES]
        temp_index = feature_names.index(TEMP_NAME)
        const_indices = [feature_names.index(name) for name in CONST_NAMES]
        
        # 3. Load scalers (using .joblib from Code 2)
        scaler_X = joblib.load('scaler_X.joblib')
        scaler_y_reg = joblib.load('scaler_y_reg.joblib')
        
        # 4. Initialize model from config
        hidden_dims = [best_params['hidden_size']] * best_params['n_layers']
        
        model = PINN(
            input_dim=len(feature_names),
            hidden_dims=hidden_dims,
            n_reg_outputs=len(regression_target_names),
            n_classes=n_classes,
            dropout_rate=best_params['dropout']
        ).to(device)
        
        # 5. Load trained weights (using .pth from Code 2)
        model.load_state_dict(torch.load("final_best_optipinn.pth", map_location=device))
        model.eval() # Set model to evaluation mode
        
        print(f"Model and scalers loaded successfully on {device}.")
        print(f"Features: {feature_names}")
        print(f"Targets: {regression_target_names}")
        print(f"Temp Idx: {temp_index}, Width Idxs: {width_indices}, Const Idxs: {const_indices}")
        return True
        
    except FileNotFoundError as e:
        messagebox.showerror("Error", f"Missing file: {e.filename}\n\nPlease ensure all artifacts (.pth, .joblib, .json) are in the same directory.")
        return False
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred during loading: {e}")
        return False

# ======================================================================
# 4. Core Inverse Prediction Logic (From Code 2 - more robust)
# ======================================================================
def run_inverse_prediction(target_performance_dict, target_temp, fixed_consts_dict):
    """
    Runs the inverse prediction optimization, targeting ONLY the widths.
    """
    
    # 1. Scale Target Performance
    target_perf_values = np.array([target_performance_dict[m] for m in regression_target_names]).reshape(1, -1)
    target_perf_scaled = torch.tensor(scaler_y_reg.transform(target_perf_values), dtype=torch.float32).to(device)

    # 2. Prepare Fixed Inputs (Temp + Constants)
    
    # Create a placeholder for the full feature input
    full_input_scaled = torch.zeros(1, len(feature_names), device=device)
    
    # -- Temperature (User-defined) --
    mu_temp = scaler_X.mean_[temp_index]
    std_temp = scaler_X.scale_[temp_index]
    val_temp_scaled = (target_temp - mu_temp) / (std_temp + 1e-8)
    full_input_scaled[0, temp_index] = val_temp_scaled

    # -- Constants (Notebook-defined) --
    for i, name in enumerate(CONST_NAMES):
        const_val = fixed_consts_dict[name]
        const_idx = const_indices[i]
        mu_const = scaler_X.mean_[const_idx]
        std_const = scaler_X.scale_[const_idx]
        val_const_scaled = (const_val - mu_const) / (std_const + 1e-8)
        full_input_scaled[0, const_idx] = val_const_scaled
        
    # 3. Initialize Trainable Widths
    mu_widths = torch.tensor(scaler_X.mean_[width_indices], dtype=torch.float32, device=device)
    std_widths = torch.tensor(scaler_X.scale_[width_indices], dtype=torch.float32, device=device)
    
    # Initialize raw values around the (unscaled) mean for a good starting point
    unscaled_mean_widths = torch.tensor(scaler_X.mean_[width_indices], dtype=torch.float32, device=device)
    # Inverse softplus: log(exp(x) - 1)
    # Add small epsilon to avoid log(0) if mean is tiny
    inv_softplus_start = torch.log(torch.exp(unscaled_mean_widths) - 1.0 + 1e-8) 
    
    inv_widths_raw = inv_softplus_start.clone().detach().requires_grad_(True)

    # Optimizer targeting ONLY the raw width values
    inv_optimizer = optim.Adam([inv_widths_raw], lr=0.1)
    
    # 4. Optimization Loop
    num_steps = 1000
    for step in range(num_steps):
        inv_optimizer.zero_grad()
        
        # --- Apply Positive Constraint ---
        # F.softplus ensures widths_phys is always > 0
        widths_phys = F.softplus(inv_widths_raw) 
        
        # Scale the positive physical widths
        widths_scaled = (widths_phys - mu_widths) / (std_widths + 1e-8)
        
        # --- Re-assemble Full Input Tensor ---
        # Place the scaled widths into their correct positions
        for i, idx in enumerate(width_indices):
            full_input_scaled[0, idx] = widths_scaled[i]
        
        # Run the model
        pred_reg_scaled, _ = model(full_input_scaled)
        
        # Calculate Loss
        loss_inv = F.mse_loss(pred_reg_scaled, target_perf_scaled)
        
        # Stop if loss is tiny
        if loss_inv.item() < 1e-7:
            break
            
        loss_inv.backward()
        inv_optimizer.step()

    # 5. Decode Final Results
    with torch.no_grad():
        final_widths = F.softplus(inv_widths_raw).cpu().numpy()
        
        inverse_result = {name: val for name, val in zip(WIDTH_NAMES, final_widths)}
        
    return inverse_result, loss_inv.item()

# ======================================================================
# 5. Tkinter GUI Application (Merged)
# ======================================================================
class CircuitInverterApp:
    def __init__(self, root):
        self.root = root
        root.title("Circuit Inverse Design (RM-OptiPINN)")
        root.geometry("600x650")

        # Style
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Main frame
        main_frame = ttk.Frame(root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- 1. Target Performance Inputs ---
        target_frame = ttk.Labelframe(main_frame, text="Target Performance Metrics", padding="10")
        target_frame.pack(fill=tk.X, pady=5)
        
        self.target_entries = {}
        # Pre-filled example values (from Code 1 / Code 2)
        default_targets = {
            'Gain(dB)': 52.2662, 'Bandwidth(Hz)': 25126.0, 'GBW(MHz)': 28.5279,
            'Power(uW)': 2145.86, 'PM(degree)': 64.1203, 'GM(dB)': 8.36547,
            'PSRR(dB)': 48.3298, 'SlewRate (V/us)': 6.8029, 'CMRR(dB)': 60.292
        }
        
        # Build GUI from dynamically loaded names
        for i, name in enumerate(regression_target_names):
            row = i // 2
            col = (i % 2) * 2
            ttk.Label(target_frame, text=name).grid(row=row, column=col, padx=5, pady=5, sticky="w")
            var = tk.StringVar(value=f"{default_targets.get(name, 0.0)}")
            entry = ttk.Entry(target_frame, textvariable=var, width=15)
            entry.grid(row=row, column=col + 1, padx=5, pady=5)
            self.target_entries[name] = var

        # --- 2. Fixed Conditions Inputs ---
        cond_frame = ttk.Labelframe(main_frame, text="Fixed Operating Conditions", padding="10")
        cond_frame.pack(fill=tk.X, pady=5)
        
        self.condition_entries = {}
        
        # Temperature (User input)
        ttk.Label(cond_frame, text=TEMP_NAME).grid(row=0, column=0, padx=5, pady=5, sticky="w")
        temp_var = tk.StringVar(value="-40.0") # Default temp
        ttk.Entry(cond_frame, textvariable=temp_var, width=15).grid(row=0, column=1, padx=5, pady=5)
        self.condition_entries[TEMP_NAME] = temp_var
        
        # Constants (Prefilled, read-only from Code 2's dict)
        self.constants_dict = {'Idc(uA)': 130.0, 'Length(um)': 0.18, 'CC(pF)': 55.0, 'CL(pF)': 10.0}
        for i, name in enumerate(CONST_NAMES):
            val = self.constants_dict.get(name, 0.0) # Get value from dict
            ttk.Label(cond_frame, text=name).grid(row=i+1, column=0, padx=5, pady=5, sticky="w")
            var = tk.StringVar(value=f"{val}")
            entry = ttk.Entry(cond_frame, textvariable=var, width=15, state="readonly")
            entry.grid(row=i+1, column=1, padx=5, pady=5)

        # --- 3. Prediction Button ---
        self.predict_button = ttk.Button(main_frame, text="Predict Widths", command=self.start_prediction_thread)
        self.predict_button.pack(pady=10, fill=tk.X)
        
        # --- 4. Results Display ---
        result_frame = ttk.Labelframe(main_frame, text="Predicted Widths (Optimized)", padding="10")
        result_frame.pack(fill=tk.X, pady=5)
        
        self.result_vars = {}
        for i, name in enumerate(WIDTH_NAMES):
            ttk.Label(result_frame, text=name).grid(row=i, column=0, padx=5, pady=5, sticky="w")
            var = tk.StringVar(value="---")
            entry = ttk.Entry(result_frame, textvariable=var, width=20, state="readonly", justify="center")
            entry.grid(row=i, column=1, padx=5, pady=5)
            self.result_vars[name] = var
            
        # --- 5. Status Bar ---
        self.status_var = tk.StringVar(value="Ready. Load artifacts to begin.")
        status_bar = ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding="2 5")
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def start_prediction_thread(self):
        """
        Starts the inverse prediction in a separate thread to avoid freezing the GUI.
        """
        self.predict_button.config(state="disabled")
        self.status_var.set("Working... (Optimization in progress)")
        
        # Clear previous results
        for name, var in self.result_vars.items():
            var.set("---")
            
        # Launch in a daemon thread
        threading.Thread(target=self.run_prediction, daemon=True).start()

    def run_prediction(self):
        """
        Gathers inputs, runs model, and posts results back to GUI.
        (This runs in the background thread)
        """
        try:
            # 1. Gather Target Inputs
            target_dict = {}
            for name, var in self.target_entries.items():
                target_dict[name] = float(var.get())
            
            # 2. Gather Condition Inputs
            target_temp = float(self.condition_entries[TEMP_NAME].get())
            # Constants are loaded from the internal dict, not the UI
            fixed_consts = self.constants_dict

            # 3. Run Model
            start_time = time.time()
            result_dict, final_loss = run_inverse_prediction(target_dict, target_temp, fixed_consts)
            end_time = time.time()
            
            result_package = {
                "results": result_dict,
                "loss": final_loss,
                "time": end_time - start_time
            }
            # 4. Post results back to main thread
            self.root.after(0, self.update_gui_results, result_package, None)

        except ValueError as e:
            # Handle bad user input (e.g., "abc" in an entry box)
            self.root.after(0, self.update_gui_results, None, f"Input Error: Please enter valid numbers. {e}")
        except Exception as e:
            # Handle any other model errors
            self.root.after(0, self.update_gui_results, None, f"Error: {e}")

    def update_gui_results(self, result_package, error_msg):
        """
        Updates the GUI with results or an error message.
        (This runs safely in the main thread)
        """
        if error_msg:
            self.status_var.set(f"Error.")
            messagebox.showerror("Error", error_msg)
        elif result_package:
            result_dict = result_package["results"]
            for name, var in self.result_vars.items():
                var.set(f"{result_dict[name]:.6f} um")
            
            status_msg = f"Done in {result_package['time']:.2f}s. Final Loss: {result_package['loss']:.4e}"
            self.status_var.set(status_msg)
        
        self.predict_button.config(state="normal")


# ======================================================================
# 6. Run the Application (From Code 2 - safer loading)
# ======================================================================
if __name__ == "__main__":
    root = tk.Tk()
    
    # Try to load artifacts *before* creating the app
    # This is necessary so the GUI can be built with the loaded names
    if not load_artifacts():
        # If loading fails, show error and exit
        root.withdraw() # Hide the (empty) root window
        sys.exit("Failed to load model artifacts. Exiting.")
    
    # If loading succeeded, create and run the app
    app = CircuitInverterApp(root)
    app.status_var.set("Ready.")
    root.mainloop()