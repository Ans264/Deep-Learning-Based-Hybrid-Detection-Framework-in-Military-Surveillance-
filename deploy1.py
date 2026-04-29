import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as torch_init
import matplotlib
matplotlib.use('Agg') # Use 'Agg' backend for saving plots in a server
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time
from flask import Flask, request, render_template_string, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename

# --- 0. Flask App Setup ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['STATIC_FOLDER'] = 'static'
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 50  # 50 MB max upload size

# --- 1. Model Definitions (Copied from your previous scripts) ---

def weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        torch_init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)

def process_features_for_inference(feat, length):
    new_feat = np.zeros((length, feat.shape[1])).astype(np.float32)
    r = np.linspace(0, len(feat), length + 1, dtype=int)
    for i in range(length):
        if r[i] != r[i + 1]:
            new_feat[i, :] = np.mean(feat[r[i]:r[i + 1], :], 0)
        else:
            new_feat[i, :] = feat[r[i], :]
    return new_feat

class _NonLocalBlockND(nn.Module):
    def __init__(self, in_channels, inter_channels=None, dimension=3, sub_sample=True, bn_layer=True):
        super(_NonLocalBlockND, self).__init__()
        assert dimension in [1, 2, 3]
        self.dimension = dimension
        self.sub_sample = sub_sample
        self.in_channels = in_channels
        self.inter_channels = inter_channels
        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1
        if dimension == 3: conv_nd, max_pool_layer, bn = nn.Conv3d, nn.MaxPool3d(kernel_size=(1, 2, 2)), nn.BatchNorm3d
        elif dimension == 2: conv_nd, max_pool_layer, bn = nn.Conv2d, nn.MaxPool2d(kernel_size=(2, 2)), nn.BatchNorm2d
        else: conv_nd, max_pool_layer, bn = nn.Conv1d, nn.MaxPool1d(kernel_size=(2)), nn.BatchNorm1d
        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        if bn_layer:
            self.W = nn.Sequential(conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0), bn(self.in_channels))
            nn.init.constant_(self.W[1].weight, 0); nn.init.constant_(self.W[1].bias, 0)
        else:
            self.W = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0)
            nn.init.constant_(self.W.weight, 0); nn.init.constant_(self.W.bias, 0)
        self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        if sub_sample: self.g = nn.Sequential(self.g, max_pool_layer); self.phi = nn.Sequential(self.phi, max_pool_layer)
    def forward(self, x, return_nl_map=False):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)
        N = f.size(-1); f_div_C = f / N
        y = torch.matmul(f_div_C, g_x).permute(0, 2, 1).contiguous().view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y); z = W_y + x
        if return_nl_map: return z, f_div_C
        return z

class NONLocalBlock1D(_NonLocalBlockND):
    def __init__(self, in_channels, inter_channels=None, sub_sample=True, bn_layer=True):
        super(NONLocalBlock1D, self).__init__(in_channels, inter_channels=inter_channels, dimension=1, sub_sample=sub_sample, bn_layer=bn_layer)

class Aggregate(nn.Module):
    def __init__(self, len_feature):
        super(Aggregate, self).__init__()
        bn = nn.BatchNorm1d
        self.len_feature = len_feature
        self.conv_1 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=3, stride=1,dilation=1, padding=1), nn.ReLU(), bn(512))
        self.conv_4 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=1, stride=1, padding=0, bias = False), nn.ReLU())
        self.conv_5 = nn.Sequential(nn.Conv1d(in_channels=1024, out_channels=len_feature, kernel_size=3, stride=1, padding=1, bias=False), nn.ReLU(), bn(len_feature))
        self.non_local = NONLocalBlock1D(512, sub_sample=False, bn_layer=True)
    def forward(self, x):
            out = x.permute(0, 2, 1); residual = out
            out1 = self.conv_1(out); out_d = out1
            out = self.conv_4(out) 
            out = self.non_local(out)
            out = torch.cat((out_d, out), dim=1)
            out = self.conv_5(out)
            out = out + residual
            out = out.permute(0, 2, 1)
            return out

class Model(nn.Module):
    def __init__(self, n_features, batch_size):
        super(Model, self).__init__()
        self.batch_size = batch_size
        self.num_segments = 32
        self.Aggregate = Aggregate(len_feature=n_features)
        self.fc1 = nn.Linear(n_features, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        self.drop_out = nn.Dropout(0.7)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.apply(weight_init)
        
    def forward(self, inputs, device):
        bs, ncrops, t, f = inputs.size()
        out = inputs.reshape(-1, t, f)
        out = self.Aggregate(out); out = self.drop_out(out)
        features = out
        scores = self.relu(self.fc1(features)); scores = self.drop_out(scores)
        scores = self.relu(self.fc2(scores)); scores = self.drop_out(scores)
        scores = self.sigmoid(self.fc3(scores))
        scores = scores.view(bs, ncrops, -1).mean(1)
        scores = scores.unsqueeze(dim=2)
        return scores # Simplified output

# --- 2. Main Analysis Logic (Adapted for Flask) ---

def run_analysis_on_npy(npy_path, weights_path, feature_size, static_folder):
    """
    Loads a SINGLE .npy file, runs inference, and saves the plot.
    Returns a dictionary with results.
    """
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {DEVICE}")
    
    # --- Hardcoded settings from your analysis script ---
    FPS = 30
    SEGMENT_LENGTH = 32
    REPEAT_FACTOR = 16
    
    # --- Load Model ---
    try:
        model = Model(n_features=feature_size, batch_size=1) 
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        model = model.to(DEVICE)
        model.eval()
        print(f"Successfully loaded model from {weights_path}")
    except Exception as e:
        return {"error": f"Error loading model weights: {e}"}

    # --- Load and Process SINGLE NPY File ---
    try:
        print(f"Loading features from: {npy_path}")
        features_np = np.load(npy_path, allow_pickle=True).astype(np.float32)
        
        if features_np.shape[1] != feature_size:
            return {"error": f"Feature size mismatch! NPY has {features_np.shape[1]} dims, model expects {feature_size}."}
            
        features_processed = process_features_for_inference(features_np, SEGMENT_LENGTH)
        features_tensor = torch.from_numpy(features_processed).unsqueeze(0).unsqueeze(2)
        features_tensor = features_tensor.tile((1, 1, 10, 1)) # tile 10 crops
        features_tensor = features_tensor.permute(0, 2, 1, 3).to(DEVICE)
        
    except Exception as e:
        return {"error": f"Error loading or processing NPY file {npy_path}: {e}"}

    # --- Run Inference ---
    try:
        with torch.no_grad():
            logits = model(features_tensor, DEVICE)
        
        scores = logits.squeeze().cpu().numpy()
        if scores.ndim == 0:
            scores = np.array([scores])
            
        all_frame_scores = np.repeat(scores, REPEAT_FACTOR)
        print(f"Inference complete. Generated {len(all_frame_scores)} score frames.")
        
    except Exception as e:
        return {"error": f"An error occurred during model inference: {e}"}

    # --- Plot Results ---
    try:
        num_frames = len(all_frame_scores)
        time_axis = np.arange(num_frames) / FPS
        threshold = 0.5
        
        plt.figure(figsize=(20, 5))
        ax1 = plt.gca()
        ax1.plot(time_axis, all_frame_scores, label="Anomaly Scores", color='red', linewidth=1.5)
        
        # Shade anomaly regions
        ax1.fill_between(time_axis, 0, 1, where=all_frame_scores >= threshold, 
                         color='red', alpha=0.3, label='Detected Anomaly (Score >= 0.5)')
        
        ax1.set_xlabel(f"Time (seconds) - Assuming {FPS} FPS")
        ax1.set_ylabel("Anomaly Score (0=Normal, 1=Anomaly)")
        
        npy_filename = os.path.basename(npy_path)
        ax1.set_title(f"Anomaly Detection for: {npy_filename}")
        
        ax1.set_ylim(0, 1)
        ax1.set_xlim(0, num_frames / FPS) # Set X-axis to the exact length
        ax1.legend(loc='upper left')
        ax1.grid(True, linestyle='--', alpha=0.3)
        
        # Save the plot to a unique file in the static directory
        plot_filename = f"plot_{int(time.time())}.png"
        plot_path = os.path.join(static_folder, plot_filename)
        plt.savefig(plot_path)
        plt.close() # Close the plot to free memory
        print(f"Plot saved to {plot_path}")

        return {
            "plot_filename": plot_filename,
            "file_name": npy_filename
        }
    except Exception as e:
        return {"error": f"An error occurred during plotting: {e}"}

# --- 3. Flask HTML Template ---

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Single File Anomaly Detection</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { font-family: 'Inter', sans-serif; }
        .spinner {
            border: 4px solid rgba(0, 0, 0, 0.1);
            border-left-color: #4f46e5;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body class="bg-gray-100 min-h-screen flex items-center justify-center p-8">
    <div class="bg-white rounded-lg shadow-2xl p-8 max-w-4xl w-full">
        <h1 class="text-3xl font-bold text-center text-gray-800 mb-6">Single File Anomaly Detection</h1>

        <form method="POST" enctype="multipart/form-data" id="upload-form" class="space-y-6">
            <div>
                <label for="npy_file" class="block text-sm font-medium text-gray-700">1. Upload .NPY Feature File</label>
                <input type="file" name="npy_file" id="npy_file" required accept=".npy"
                       class="mt-1 block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4
                              file:rounded-md file:border-0 file:text-sm file:font-semibold
                              file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100
                              border border-gray-300 rounded-md cursor-pointer">
            </div>

            <div>
                <label for="weights_path" class="block text-sm font-medium text-gray-700">2. Model Weights Path (Server-side)</label>
                <input type="text" name="weights_path" id="weights_path" required
                       value="{{ weights_path | default('weights_ucf_crime_gdrive/best_model.pth') }}"
                       class="mt-1 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500">
            </div>
            
            <div>
                <button type="submit" id="submit-btn"
                        class="w-full flex justify-center py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-indigo-500">
                    Run Analysis
                </button>
            </div>
        </form>

        <div id="loading" class="hidden flex-col items-center justify-center mt-8">
            <div class="spinner"></div>
            <p class="text-gray-600 mt-2">Analyzing file...</p>
        </div>

        {% if error_message %}
            <div id="error" class="mt-8 p-4 bg-red-100 border border-red-400 text-red-700 rounded-md">
                <h3 class="font-bold">Error:</h3>
                <p>{{ error_message }}</p>
            </div>
        {% endif %}

        {% if plot_url %}
            <div id="results" class="mt-8">
                <h2 class="text-2xl font-bold text-gray-800 mb-4">Results for: {{ file_name }}</h2>
                
                <div class="bg-gray-50 p-4 rounded-md shadow-inner overflow-x-auto">
                    <img src="{{ plot_url }}" alt="Anomaly Score Plot" class="min-w-[700px]">
                </div>
            </div>
        {% endif %}

    </div>

    <script>
        // Show loading spinner on form submit
        document.getElementById('upload-form').addEventListener('submit', function() {
            document.getElementById('submit-btn').classList.add('hidden');
            document.getElementById('loading').classList.remove('hidden');
            document.getElementById('loading').classList.add('flex');
            var results = document.getElementById('results');
            if (results) results.style.display = 'none';
            var error = document.getElementById('error');
            if (error) error.style.display = 'none';
        });
    </script>
</body>
</html>
"""

# --- 4. Flask Routes ---

@app.route('/', methods=['GET', 'POST'])
def index():
    # Hardcode server-side paths here
    FEATURE_SIZE = 768  # Hardcoding feature size

    if request.method == 'POST':
        # Check if the post request has the file part
        if 'npy_file' not in request.files:
            return render_template_string(HTML_TEMPLATE, 
                                          error_message="No .npy file selected.",
                                          weights_path=request.form.get('weights_path'))
        
        file = request.files['npy_file']
        
        if file.filename == '':
            return render_template_string(HTML_TEMPLATE, 
                                          error_message="No .npy file selected.",
                                          weights_path=request.form.get('weights_path'))
        
        if file and file.filename.endswith('.npy'):
            # Get form data
            weights_path = request.form.get('weights_path', "C:/Users/ANSUMAN/Downloads/weights_ucf_crime_gdrive/best_model.pth")
            
            # Save uploaded NPY file
            filename = secure_filename(file.filename)
            npy_save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(npy_save_path)
            print(f"File saved to {npy_save_path}")

            # Run the main analysis function
            results = run_analysis_on_npy(
                npy_path=npy_save_path,
                weights_path=weights_path,
                feature_size=FEATURE_SIZE, # Use hardcoded size
                static_folder=app.config['STATIC_FOLDER']
            )

            # Clean up the uploaded file
            if os.path.exists(npy_save_path):
                os.remove(npy_save_path)

            if "error" in results:
                return render_template_string(HTML_TEMPLATE, 
                                            error_message=results["error"],
                                            weights_path=weights_path)
            
            # Pass results back to the template
            plot_url = url_for('static', filename=results['plot_filename'])
            return render_template_string(HTML_TEMPLATE, 
                                        plot_url=plot_url, 
                                        file_name=results['file_name'],
                                        weights_path=weights_path)
        else:
            return render_template_string(HTML_TEMPLATE, 
                                          error_message="Invalid file type. Please upload a .npy file.",
                                          weights_path=request.form.get('weights_path'))
    
    # GET request: just show the empty form
    return render_template_string(HTML_TEMPLATE, 
                                  plot_url=None, 
                                  file_name=None, 
                                  error_message=None,
                                  weights_path="C:/Users/ANSUMAN/Downloads/weights_ucf_crime_gdrive/best_model.pth")

if __name__ == "__main__":
    # Create necessary folders if they don't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)
    
    # Run the Flask app on localhost
    print("\n--- Starting Flask Server for Single File Analysis ---")
    print(f"Access the application at: http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)