from flask import Flask, request, send_file, jsonify
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import io
import os

import threading
_plot_lock = threading.Lock()

app = Flask(__name__)

# ─── HTML (embedded so no templates folder needed) ───────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Antenna Plot Generator</title>
  <link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg: #0e0e12; --surface: #16161c; --border: #2a2a35;
      --accent: #e63946; --accent2: #ff6b6b;
      --text: #f0f0f5; --muted: #888899; --success: #2ecc71;
    }
    body {
      background: var(--bg); color: var(--text);
      font-family: 'DM Sans', sans-serif;
      min-height: 100vh; display: flex; flex-direction: column;
      align-items: center; padding: 40px 20px 80px;
    }
    header { text-align: center; margin-bottom: 48px; }
    .logo {
      font-family: 'Space Mono', monospace; font-size: 11px;
      letter-spacing: 4px; color: var(--accent);
      text-transform: uppercase; margin-bottom: 16px;
    }
    h1 { font-size: clamp(28px, 5vw, 48px); font-weight: 600; line-height: 1.1; margin-bottom: 12px; }
    h1 span { color: var(--accent); }
    .subtitle { color: var(--muted); font-size: 15px; max-width: 480px; margin: 0 auto; line-height: 1.6; }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 16px; padding: 40px; width: 100%; max-width: 580px;
    }
    .plot-types { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 28px; }
    .plot-btn {
      background: var(--bg); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px 8px; cursor: pointer;
      text-align: center; transition: all 0.2s; color: var(--muted);
      font-family: 'DM Sans', sans-serif; font-size: 13px;
    }
    .plot-btn .icon { font-size: 20px; display: block; margin-bottom: 6px; }
    .plot-btn:hover { border-color: var(--accent); color: var(--text); }
    .plot-btn.active { border-color: var(--accent); background: rgba(230,57,70,0.12); color: var(--text); }
    .upload-area {
      border: 2px dashed var(--border); border-radius: 12px;
      padding: 36px 24px; text-align: center; cursor: pointer;
      transition: all 0.2s; margin-bottom: 24px; position: relative;
    }
    .upload-area:hover, .upload-area.dragover { border-color: var(--accent); background: rgba(230,57,70,0.05); }
    .upload-area input[type="file"] { position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%; }
    .upload-icon { font-size: 36px; margin-bottom: 12px; }
    .upload-text { font-size: 14px; color: var(--muted); line-height: 1.6; }
    .upload-text strong { color: var(--text); }
    .file-name { margin-top: 10px; font-size: 13px; color: var(--accent2); font-family: 'Space Mono', monospace; }
    .submit-btn {
      width: 100%; padding: 16px; background: var(--accent); color: white;
      border: none; border-radius: 10px; font-size: 15px; font-weight: 600;
      font-family: 'DM Sans', sans-serif; cursor: pointer; transition: all 0.2s; letter-spacing: 0.5px;
    }
    .submit-btn:hover { background: var(--accent2); transform: translateY(-1px); }
    .submit-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
    .status { margin-top: 20px; padding: 14px 18px; border-radius: 10px; font-size: 14px; display: none; }
    .status.loading { display: flex; align-items: center; gap: 10px; background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--muted); }
    .status.error { display: block; background: rgba(230,57,70,0.1); border: 1px solid var(--accent); color: var(--accent2); }
    .status.success { display: block; background: rgba(46,204,113,0.1); border: 1px solid var(--success); color: var(--success); }
    .spinner { width: 18px; height: 18px; border: 2px solid var(--border); border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite; flex-shrink: 0; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .formats { margin-top: 32px; padding-top: 24px; border-top: 1px solid var(--border); }
    .formats-title { font-size: 11px; letter-spacing: 3px; text-transform: uppercase; color: var(--muted); margin-bottom: 14px; font-family: 'Space Mono', monospace; }
    .format-list { display: flex; flex-direction: column; gap: 8px; }
    .format-item { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
    .format-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }
    footer { margin-top: 48px; font-size: 12px; color: var(--muted); text-align: center; }
  </style>
</head>
<body>
  <header>
    <div class="logo">⬛ Antenna Tools</div>
    <h1>Antenna <span>Plot</span> Generator</h1>
    <p class="subtitle">Upload your simulation data and get publication-quality plots instantly — no Origin, no MATLAB required.</p>
  </header>
  <div class="card">
    <div class="plot-types" id="plotTypes">
      <button class="plot-btn active" data-value="s11"><span class="icon">📉</span>S11</button>
      <button class="plot-btn" data-value="vswr"><span class="icon">📈</span>VSWR</button>
      <button class="plot-btn" data-value="gain"><span class="icon">📡</span>Gain</button>
      <button class="plot-btn" data-value="axial_ratio"><span class="icon">🔄</span>Axial Ratio</button>
      <button class="plot-btn" data-value="radiation"><span class="icon">🌐</span>Radiation Pattern</button>
    </div>
    <form id="plotForm">
      <input type="hidden" name="plot_type" id="plotTypeInput" value="s11"/>
      <div class="upload-area" id="uploadArea">
        <input type="file" name="datafile" id="fileInput" accept=".txt,.csv,.dat"/>
        <div class="upload-icon">📂</div>
        <div class="upload-text"><strong>Click to upload</strong> or drag & drop<br/>Supports .txt, .csv, .dat files</div>
        <div class="file-name" id="fileName"></div>
      </div>
      <button type="submit" class="submit-btn" id="submitBtn">Generate Plot</button>
    </form>
    <div class="status" id="status"></div>
    <div class="formats">
      <div class="formats-title">Supported Data Formats</div>
      <div class="format-list">
        <div class="format-item"><div class="format-dot"></div>S11 / VSWR / Gain / Axial Ratio: two-column (Frequency, Value)</div>
        <div class="format-item"><div class="format-dot"></div>Radiation Pattern: three-column (Theta, Phi, Gain) — CST / HFSS export</div>
        <div class="format-item"><div class="format-dot"></div>Lines starting with # are treated as comments and ignored</div>
      </div>
    </div>
  </div>
  <footer>Built for antenna & RF engineers · Export-ready 200 DPI PNG</footer>
  <script>
    const btns = document.querySelectorAll('.plot-btn');
    const plotTypeInput = document.getElementById('plotTypeInput');
    btns.forEach(btn => {
      btn.addEventListener('click', () => {
        btns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        plotTypeInput.value = btn.dataset.value;
      });
    });
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    fileInput.addEventListener('change', () => { fileName.textContent = fileInput.files[0]?.name || ''; });
    const uploadArea = document.getElementById('uploadArea');
    uploadArea.addEventListener('dragover', e => { e.preventDefault(); uploadArea.classList.add('dragover'); });
    uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
    uploadArea.addEventListener('drop', () => uploadArea.classList.remove('dragover'));
    const form = document.getElementById('plotForm');
    const status = document.getElementById('status');
    const submitBtn = document.getElementById('submitBtn');
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!fileInput.files[0]) {
        status.className = 'status error';
        status.textContent = '⚠️ Please select a file first.';
        return;
      }
      submitBtn.disabled = true;
      status.className = 'status loading';
      status.innerHTML = '<div class="spinner"></div> Generating your plot…';
      const formData = new FormData(form);
      try {
        const res = await fetch('/plot', { method: 'POST', body: formData });
        if (!res.ok) { const err = await res.json(); throw new Error(err.error || 'Server error'); }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = plotTypeInput.value + '_plot.png'; a.click();
        URL.revokeObjectURL(url);
        status.className = 'status success';
        status.textContent = '✅ Plot downloaded successfully!';
      } catch (err) {
        status.className = 'status error';
        status.textContent = '❌ Error: ' + err.message;
      } finally { submitBtn.disabled = false; }
    });
  </script>
</body>
</html>"""

# ─── Helpers ─────────────────────────────────────────────────────────────────

def style_axes(ax, xlabel, ylabel):
    ax.set_facecolor('white')
    ax.set_xlabel(xlabel, fontsize=17, fontweight='bold', color='black', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=17, fontweight='bold', color='black', labelpad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2.5)
    ax.tick_params(which='major', direction='in', length=8, width=2.0,
                   colors='black', top=True, right=True, labelcolor='black', labelsize=14)
    ax.tick_params(which='minor', direction='in', length=4, width=1.2,
                   colors='black', top=True, right=True)
    ax.grid(False)

def add_legend(ax, label, loc='upper left', bbox=(0.05, 0.55)):
    legend = ax.legend([label], loc=loc, bbox_to_anchor=bbox,
                       fontsize=14, frameon=True, facecolor='white',
                       edgecolor='black', labelcolor='black',
                       handlelength=2.5, borderpad=0.7)
    for line in legend.get_lines():
        line.set_linewidth(3.5)

def parse_two_col(fileobj):
    freqs, vals = [], []
    for line in fileobj.read().decode('utf-8', errors='ignore').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                freqs.append(float(parts[0]))
                vals.append(float(parts[1]))
            except:
                pass
    return np.array(freqs), np.array(vals)

def parse_radiation(fileobj):
    theta_all, phi_all, gain_all = [], [], []
    for line in fileobj.read().decode('utf-8', errors='ignore').splitlines():
        line = line.strip()
        if not line or line.startswith('Theta') or line.startswith('---'):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                theta_all.append(float(parts[0]))
                phi_all.append(float(parts[1]))
                gain_all.append(float(parts[2]))
            except:
                pass
    return np.array(theta_all), np.array(phi_all), np.array(gain_all)

def build_360(theta_all, phi_all, gain_all):
    unique_phis = np.unique(phi_all)
    pos_phis = unique_phis[unique_phis >= 0]
    neg_phis = unique_phis[unique_phis < 0]

    if len(pos_phis) == 0:
        raise ValueError("No non-negative phi values found in radiation data.")

    phi_pos = pos_phis[0]
    mask_pos = phi_all == phi_pos
    t_pos = theta_all[mask_pos]
    g_pos = gain_all[mask_pos]

    if len(neg_phis) == 0:
        # Only one cut available — mirror it to make a full 360
        angles = np.deg2rad(t_pos)
        gains = g_pos
        idx = np.argsort(angles)
        angles = angles[idx]; gains = gains[idx]
        angles = np.append(angles, angles[0] + 2*np.pi)
        gains  = np.append(gains, gains[0])
        return angles, gains

    phi_neg = neg_phis[-1]
    mask_neg = phi_all == phi_neg
    t_neg = theta_all[mask_neg]; g_neg = gain_all[mask_neg]
    idx = np.argsort(t_neg); t_neg = t_neg[idx]; g_neg = g_neg[idx]
    angles = np.concatenate([np.deg2rad(t_pos), np.deg2rad(360 - t_neg)])
    gains  = np.concatenate([g_pos, g_neg])
    idx = np.argsort(angles)
    angles = angles[idx]; gains = gains[idx]
    angles = np.append(angles, angles[0] + 2*np.pi)
    gains  = np.append(gains,  gains[0])
    return angles, gains

def fig_to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close(fig)
    return buf

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return HTML

@app.route('/plot', methods=['POST'])
def plot():
    plot_type = request.form.get('plot_type')
    f = request.files.get('datafile')
    if not f:
        return jsonify({'error': 'No file uploaded'}), 400

    with _plot_lock:
        return _generate_plot(plot_type, f)


def _generate_plot(plot_type, f):
    fig = None
    try:
        if plot_type == 's11':
            freqs, s11 = parse_two_col(f)
            fig, ax = plt.subplots(figsize=(8.5, 7))
            fig.patch.set_facecolor('white')
            ax.plot(freqs, s11, color='red', linewidth=3.5)
            ax.set_xlim(freqs.min() * 0.99, freqs.max() * 1.01)
            ax.set_ylim(min(s11.min() * 1.1, -5), 0.5)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, integer=True))
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(2.5))
            style_axes(ax, 'Frequency (MHz)', 'Magnitude of $S_{11}$ (dB)')
            add_legend(ax, 'S11')
            fig.tight_layout(pad=1.5)
            return send_file(fig_to_png(fig), mimetype='image/png',
                             download_name='S11_plot.png', as_attachment=True)

        elif plot_type == 'vswr':
            freqs, vswr = parse_two_col(f)
            vswr_plot = np.clip(vswr, 1, 20)
            fig, ax = plt.subplots(figsize=(8.5, 7))
            fig.patch.set_facecolor('white')
            ax.plot(freqs, vswr_plot, color='red', linewidth=3.5)
            ax.set_xlim(freqs.min() * 0.99, freqs.max() * 1.01)
            ax.set_ylim(1, 20)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, integer=True))
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
            style_axes(ax, 'Frequency (MHz)', 'VSWR')
            add_legend(ax, 'VSWR', bbox=(0.35, 0.55))
            fig.tight_layout(pad=1.5)
            return send_file(fig_to_png(fig), mimetype='image/png',
                             download_name='VSWR_plot.png', as_attachment=True)

        elif plot_type == 'gain':
            freqs, gain = parse_two_col(f)
            fig, ax = plt.subplots(figsize=(8.5, 7))
            fig.patch.set_facecolor('white')
            ax.plot(freqs, gain, color='red', linewidth=3.5, marker='o',
                    markersize=7, markerfacecolor='red')
            ax.set_xlim(freqs.min() * 0.99, freqs.max() * 1.01)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, integer=True))
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
            ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            style_axes(ax, 'Frequency (MHz)', 'Max Gain (dBi)')
            add_legend(ax, 'Gain')
            fig.tight_layout(pad=1.5)
            return send_file(fig_to_png(fig), mimetype='image/png',
                             download_name='Gain_plot.png', as_attachment=True)

        elif plot_type == 'axial_ratio':
            freqs, ar = parse_two_col(f)
            ar_plot = np.clip(ar, 0, 10)
            fig, ax = plt.subplots(figsize=(8.5, 7))
            fig.patch.set_facecolor('white')
            ax.plot(freqs, ar_plot, color='red', linewidth=3.5)
            ax.set_xlim(freqs.min() - (freqs.max()-freqs.min())*0.02,
                        freqs.max() + (freqs.max()-freqs.min())*0.02)
            ax.set_ylim(0, 10)
            ax.axhline(y=3, color='black', linewidth=1.5, linestyle='--', alpha=0.6)
            ax.text(freqs.min(), 3.2, '3 dB', fontsize=11, color='black')
            freq_range = freqs.max() - freqs.min()
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, integer=True))
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
            style_axes(ax, 'Frequency (MHz)', 'Axial Ratio (dB)')
            add_legend(ax, 'Axial Ratio', bbox=(0.05, 0.95))
            fig.tight_layout(pad=1.5)
            return send_file(fig_to_png(fig), mimetype='image/png',
                             download_name='AxialRatio_plot.png', as_attachment=True)

        elif plot_type == 'radiation':
            theta_all, phi_all, gain_all = parse_radiation(f)
            angles, gains = build_360(theta_all, phi_all, gain_all)
            unique_phis = np.unique(phi_all)
            phi_label = f'Phi = {int(unique_phis[unique_phis >= 0][0])}\u00b0'
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            ax.plot(angles, gains, color='red', linewidth=2.8, label=phi_label)
            ax.set_ylim(-25, 12)
            ax.set_yticks([-20, -15, -10, -5, 0, 5, 10])
            ax.set_yticklabels(['-20', '-15', '-10', '-5', '0', '5', '10'], fontsize=11)
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_thetagrids(np.arange(0, 360, 30), fontsize=12)
            ax.grid(color='gray', linestyle='--', linewidth=0.6, alpha=0.5)
            ax.spines['polar'].set_edgecolor('black')
            ax.spines['polar'].set_linewidth(2.0)
            ax.set_title('Abs(Gain) [dBi]', fontsize=15, fontweight='bold', pad=20)
            legend = ax.legend(loc='lower right', bbox_to_anchor=(1.28, 0.0),
                               fontsize=13, frameon=True, facecolor='white', edgecolor='black')
            for line in legend.get_lines():
                line.set_linewidth(2.8)
            fig.tight_layout()
            return send_file(fig_to_png(fig), mimetype='image/png',
                             download_name='RadiationPattern.png', as_attachment=True)

        else:
            return jsonify({'error': 'Unknown plot type'}), 400

    except Exception as e:
        if fig is not None:
            plt.close(fig)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
