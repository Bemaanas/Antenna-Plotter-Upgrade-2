import sys
sys.setrecursionlimit(10000)

from flask import Flask, request, send_file, jsonify
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['path.simplify'] = False
matplotlib.rcParams['agg.path.chunksize'] = 0
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from scipy.interpolate import interp1d
import io, os, base64, json

app = Flask(__name__)
SESSION = {}

# ─── Parsers ─────────────────────────────────────────────────────────────────

def parse_two_col(src):
    freqs, vals = [], []
    content = src.read().decode('utf-8', errors='ignore') if hasattr(src,'read') else open(src).read()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith('#'): continue
        parts = line.split()
        if len(parts) >= 2:
            try: freqs.append(float(parts[0])); vals.append(float(parts[1]))
            except: pass
    return np.array(freqs), np.array(vals)

def parse_radiation(src):
    t, p, g = [], [], []
    content = src.read().decode('utf-8', errors='ignore') if hasattr(src,'read') else open(src).read()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith('Theta') or line.startswith('---'): continue
        parts = line.split()
        if len(parts) >= 3:
            try: t.append(float(parts[0])); p.append(float(parts[1])); g.append(float(parts[2]))
            except: pass
    return np.array(t), np.array(p), np.array(g)

def build_360(t_all, p_all, g_all):
    unique = np.unique(p_all)
    phi_pos = unique[unique >= 0][0]
    phi_neg = unique[unique < 0][-1]
    t_pos = t_all[p_all==phi_pos]; g_pos = g_all[p_all==phi_pos]
    t_neg = t_all[p_all==phi_neg]; g_neg = g_all[p_all==phi_neg]
    idx = np.argsort(t_neg); t_neg=t_neg[idx]; g_neg=g_neg[idx]
    angles = np.concatenate([np.deg2rad(t_pos), np.deg2rad(360-t_neg)])
    gains  = np.concatenate([g_pos, g_neg])
    idx = np.argsort(angles); angles=angles[idx]; gains=gains[idx]
    return np.append(angles,angles[0]+2*np.pi), np.append(gains,gains[0])

def set_x_ticks(ax, freqs, n=8):
    x_major = np.linspace(freqs.min(), freqs.max(), n)
    x_minor = np.linspace(freqs.min(), freqs.max(), n*4)
    ax.xaxis.set_major_locator(ticker.FixedLocator(x_major))
    ax.xaxis.set_minor_locator(ticker.FixedLocator(x_minor))
    ax.set_xticklabels([f'{int(round(v))}' for v in x_major])

def style_ax(ax, xlabel, ylabel, opts):
    fs_l = int(opts.get('font_size_label',17))
    fs_t = int(opts.get('font_size_tick',13))
    sw   = float(opts.get('spine_width',2.5))
    td   = opts.get('tick_direction','in')
    ax.set_facecolor(opts.get('bg_color','#ffffff'))
    ax.set_xlabel(xlabel, fontsize=fs_l, fontweight='bold', color='black', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=fs_l, fontweight='bold', color='black', labelpad=10)
    for sp in ax.spines.values(): sp.set_edgecolor('black'); sp.set_linewidth(sw)
    ax.tick_params(which='major',direction=td,length=8,width=2.0,
                   colors='black',top=True,right=True,labelcolor='black',labelsize=fs_t)
    ax.tick_params(which='minor',direction=td,length=4,width=1.2,
                   colors='black',top=True,right=True)
    ax.grid(opts.get('show_grid','false')=='true', alpha=0.3, linestyle='--')

def add_legend(ax, labels, opts, loc='upper left', bbox=(0.05,0.55)):
    lp = opts.get('legend_pos','auto')
    pos_map = {'upper_left':('upper left',(0.02,0.98)),'upper_right':('upper right',(0.98,0.98)),
               'lower_left':('lower left',(0.02,0.02)),'lower_right':('lower right',(0.98,0.02)),
               'center':('center',(0.5,0.5))}
    if lp in pos_map: loc, bbox = pos_map[lp]
    fs = int(opts.get('font_size_legend',13))
    lw = float(opts.get('line_width',3.0))
    legend = ax.legend(labels, loc=loc, bbox_to_anchor=bbox, fontsize=fs,
                       frameon=True, facecolor='white', edgecolor='black',
                       labelcolor='black', handlelength=2.5, borderpad=0.7)
    for line in legend.get_lines(): line.set_linewidth(lw)

def fig_to_buf(fig, fmt, dpi=200):
    buf = io.BytesIO()
    facecolor = fig.get_facecolor()
    if fmt in ('jpg','jpeg'):
        # Convert to RGB for JPG
        import numpy as np
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor=facecolor)
        buf.seek(0)
        from PIL import Image
        img = Image.open(buf).convert('RGB')
        buf2 = io.BytesIO()
        img.save(buf2, format='JPEG', quality=95)
        buf2.seek(0)
        plt.close(fig)
        return buf2
    else:
        fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches='tight', facecolor=facecolor)
    buf.seek(0)
    plt.close(fig)
    return buf

def fig_to_b64(fig, dpi=120):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode('utf-8')

# ─── Plot builders ────────────────────────────────────────────────────────────

def plot_cartesian(plot_type, data, opts):
    freqs = np.array(data['freqs']); vals = np.array(data['vals'])
    lc = opts.get('line_color','#cc0000')
    lw = float(opts.get('line_width',3.0))
    ls_map = {'solid':'-','dashed':'--','dotted':':','dashdot':'-.'}
    ls = ls_map.get(opts.get('line_style','solid'),'-')
    show_m = opts.get('show_markers','false')=='true'
    ms = float(opts.get('marker_size',7))
    mc = opts.get('marker_color',lc)
    font = opts.get('font_family','DejaVu Sans')
    matplotlib.rcParams['font.family'] = font
    fig_w = float(opts.get('fig_width',8.5))
    fig_h = float(opts.get('fig_height',7.0))
    x_min = float(opts['x_min']) if opts.get('x_min') else freqs.min()
    x_max = float(opts['x_max']) if opts.get('x_max') else freqs.max()

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(opts.get('bg_color','#ffffff'))

    ax.plot(freqs, vals, color=lc, linewidth=lw, linestyle=ls,
            marker='o' if show_m else 'none', markersize=ms,
            markerfacecolor=mc, markeredgecolor=mc)
    ax.set_xlim(x_min, x_max)

    if plot_type == 's11':
        ymin = float(opts['y_min']) if opts.get('y_min') else float(np.floor(vals.min()/5)*5)
        ymax = float(opts['y_max']) if opts.get('y_max') else 0.5
        ylabel = opts.get('y_label','') or 'Magnitude of $S_{11}$ (dB)'
        ylabel_label = opts.get('legend_label','') or 'S11'
        y_major = list(np.arange(ymin, ymax+1, 5))
        y_minor = list(np.arange(ymin, ymax+1, 2.5))
    elif plot_type == 'vswr':
        ymin = float(opts['y_min']) if opts.get('y_min') else 1
        ymax = float(opts['y_max']) if opts.get('y_max') else 20
        ax.get_lines()[0].set_ydata(np.clip(vals, ymin, ymax))
        ylabel = opts.get('y_label','') or 'VSWR'
        ylabel_label = opts.get('legend_label','') or 'VSWR'
        y_major = list(np.arange(2, ymax+1, 2))
        y_minor = list(np.arange(1, ymax+1, 1))
    elif plot_type == 'gain_freq':
        ymin = float(opts['y_min']) if opts.get('y_min') else float(np.floor(vals.min())-1)
        ymax = float(opts['y_max']) if opts.get('y_max') else float(np.ceil(vals.max())+1)
        ylabel = opts.get('y_label','') or 'Max Gain (dBi)'
        ylabel_label = opts.get('legend_label','') or 'Gain'
        y_major = list(np.arange(np.floor(ymin), ymax+1, 1))
        y_minor = list(np.arange(np.floor(ymin), ymax+0.5, 0.5))
    elif plot_type == 'axial_ratio':
        ymin = float(opts['y_min']) if opts.get('y_min') else 0
        ymax = float(opts['y_max']) if opts.get('y_max') else 10
        ax.get_lines()[0].set_ydata(np.clip(vals, 0, ymax))
        ylabel = opts.get('y_label','') or 'Axial Ratio (dB)'
        ylabel_label = opts.get('legend_label','') or 'Axial Ratio'
        y_major = list(np.arange(0, ymax+1, 1))
        y_minor = list(np.arange(0, ymax+0.5, 0.5))
        if opts.get('show_3db','true')=='true':
            rc = opts.get('ref_line_color','#000000')
            ax.axhline(y=3,color=rc,linewidth=1.5,linestyle='--',alpha=0.7)
            ax.text(x_min+(x_max-x_min)*0.01, 3.15, '3 dB',
                    fontsize=int(opts.get('font_size_tick',13))-1, color=rc)
    else:
        ymin=vals.min(); ymax=vals.max(); ylabel='Value'; ylabel_label='Data'
        y_major=list(np.linspace(ymin,ymax,8)); y_minor=list(np.linspace(ymin,ymax,32))

    ax.set_ylim(ymin, ymax)
    f_vis = freqs[(freqs>=x_min)&(freqs<=x_max)]
    if len(f_vis)<2: f_vis=freqs
    set_x_ticks(ax, f_vis)
    ax.yaxis.set_major_locator(ticker.FixedLocator(y_major))
    if opts.get('show_minor_ticks','true')=='true':
        ax.yaxis.set_minor_locator(ticker.FixedLocator(y_minor))
    style_ax(ax, opts.get('x_label','Frequency (MHz)'), ylabel, opts)
    if opts.get('title',''): ax.set_title(opts['title'], fontsize=int(opts.get('font_size_label',17)),
                                           fontweight='bold', pad=12)
    add_legend(ax, [ylabel_label], opts)
    plt.tight_layout(pad=1.5)
    return fig

def plot_2d_polar(data, opts, plane='both'):
    font = opts.get('font_family','DejaVu Sans')
    matplotlib.rcParams['font.family'] = font
    fig_w = float(opts.get('fig_width',8.5))
    fig_h = float(opts.get('fig_height',8.5))
    lw = float(opts.get('line_width',2.8))
    ls_map = {'solid':'-','dashed':'--','dotted':':','dashdot':'-.'}
    ls = ls_map.get(opts.get('line_style','solid'),'-')
    r_min = float(opts['y_min']) if opts.get('y_min') else -25
    r_max = float(opts['y_max']) if opts.get('y_max') else 12
    fs_t = int(opts.get('font_size_tick',12))
    fs_leg = int(opts.get('font_size_legend',13))
    bg = opts.get('bg_color','#ffffff')

    fig, ax = plt.subplots(figsize=(fig_w,fig_h), subplot_kw={'projection':'polar'})
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)

    if plane in ('e','both') and 'angles_e' in data:
        ec = opts.get('e_plane_color','#cc0000')
        el = opts.get('legend_label_e','E-plane (Phi=0°)')
        ax.plot(np.array(data['angles_e']), np.array(data['gains_e']),
                color=ec, linewidth=lw, linestyle=ls, label=el)

    if plane in ('h','both') and 'angles_h' in data:
        hc = opts.get('h_plane_color','#222222')
        hl = opts.get('legend_label_h','H-plane (Phi=90°)')
        ax.plot(np.array(data['angles_h']), np.array(data['gains_h']),
                color=hc, linewidth=lw, linestyle=ls, label=hl)

    ax.set_ylim(r_min, r_max)
    yticks = [v for v in [-25,-20,-15,-10,-5,0,5,10] if r_min<=v<=r_max]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(v) for v in yticks], fontsize=fs_t)
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0,360,30), fontsize=fs_t)
    ax.grid(color='gray',linestyle='--',linewidth=0.5,alpha=0.5)
    ax.spines['polar'].set_edgecolor('black')
    ax.spines['polar'].set_linewidth(float(opts.get('spine_width',2.0)))
    title = opts.get('title','') or 'Abs(Gain) [dBi]'
    ax.set_title(title, fontsize=int(opts.get('font_size_label',14)),
                 fontweight='bold', pad=20)
    legend = ax.legend(loc='lower right', bbox_to_anchor=(1.35,0.0),
                       fontsize=fs_leg, frameon=True, facecolor='white', edgecolor='black')
    for line in legend.get_lines(): line.set_linewidth(lw)
    plt.tight_layout()
    return fig

def plot_3d_radiation(data, opts):
    from scipy.interpolate import interp1d
    font = opts.get('font_family','DejaVu Sans')
    matplotlib.rcParams['font.family'] = font
    fig_w = float(opts.get('fig_width',10))
    fig_h = float(opts.get('fig_height',8))
    cmap_name = opts.get('colormap','jet')
    bg = opts.get('bg_3d','#1a1a2e')
    elev = float(opts.get('elev',25))
    azim = float(opts.get('azim',45))
    alpha = float(opts.get('surface_alpha',0.93))

    # Use E-plane (phi=0) or H-plane (phi=90) or whichever available
    if 'gains_e' in data:
        angles_rad = np.array(data['angles_e'])
        gains_dBi  = np.array(data['gains_e'])
        # Convert back: angles_e are full 360 in rad, extract 0..pi portion
        mask = angles_rad <= np.pi + 0.01
        theta_rad = angles_rad[mask]
        gain_dBi  = gains_dBi[mask]
    elif 'angles_h' in data:
        angles_rad = np.array(data['angles_h'])
        gains_dBi  = np.array(data['gains_h'])
        mask = angles_rad <= np.pi + 0.01
        theta_rad = angles_rad[mask]
        gain_dBi  = gains_dBi[mask]
    else:
        return None

    gain_min = gain_dBi.min()
    phi_full = np.linspace(0, 2*np.pi, 181)
    gain_interp = interp1d(theta_rad, gain_dBi, kind='cubic', fill_value='extrapolate')
    THETA, PHI = np.meshgrid(theta_rad, phi_full)
    GAIN_dBi = gain_interp(THETA)
    R = np.clip(GAIN_dBi - gain_min, 0, None)
    X = R * np.sin(THETA) * np.cos(PHI)
    Y = R * np.sin(THETA) * np.sin(PHI)
    Z = R * np.cos(THETA)

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)

    norm = plt.Normalize(GAIN_dBi.min(), GAIN_dBi.max())
    colors = plt.get_cmap(cmap_name)(norm(GAIN_dBi))
    ax.plot_surface(X, Y, Z, facecolors=colors, alpha=alpha,
                    rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)

    sm = plt.cm.ScalarMappable(cmap=cmap_name, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, aspect=12, pad=0.1)
    cbar.set_label('Gain (dBi)', color='white', fontsize=12, fontweight='bold')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    cbar.ax.yaxis.set_tick_params(color='white')

    tc = 'white'
    ax.set_xlabel('X', color=tc, fontsize=11, labelpad=8)
    ax.set_ylabel('Y', color=tc, fontsize=11, labelpad=8)
    ax.set_zlabel('Z', color=tc, fontsize=11, labelpad=8)
    ax.tick_params(colors=tc, labelsize=8)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False; pane.set_edgecolor((1,1,1,0.08))
    ax.grid(True, alpha=0.15)
    title = opts.get('title','') or '3D Radiation Pattern'
    ax.set_title(title, color='white', fontsize=int(opts.get('font_size_label',14)),
                 fontweight='bold', pad=20)
    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    return fig

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return HTML

@app.route('/upload', methods=['POST'])
def upload():
    plot_type = request.form.get('plot_type')
    f = request.files.get('datafile')
    f2 = request.files.get('datafile2')  # second file for combined E+H
    if not f: return jsonify({'error': 'No file uploaded'}), 400
    try:
        data = {'plot_type': plot_type}

        if plot_type in ('s11','vswr','gain_freq','axial_ratio'):
            freqs, vals = parse_two_col(f)
            data['freqs'] = freqs.tolist(); data['vals'] = vals.tolist()

        elif plot_type in ('polar_e','polar_h','polar_combined','polar_3d'):
            t, p, g = parse_radiation(f)
            a, gains = build_360(t, p, g)
            unique = np.unique(p)
            phi_pos = unique[unique >= 0][0]
            phi_label = f'Phi={int(phi_pos)}°'
            # Determine if E or H plane from phi value
            if abs(phi_pos) < 45 or abs(phi_pos - 180) < 45:
                data['angles_e'] = a.tolist(); data['gains_e'] = gains.tolist()
                data['phi_label_e'] = phi_label
            else:
                data['angles_h'] = a.tolist(); data['gains_h'] = gains.tolist()
                data['phi_label_h'] = phi_label

            # Second file for combined
            if f2 and f2.filename:
                t2, p2, g2 = parse_radiation(f2)
                a2, gains2 = build_360(t2, p2, g2)
                unique2 = np.unique(p2)
                phi_pos2 = unique2[unique2 >= 0][0]
                phi_label2 = f'Phi={int(phi_pos2)}°'
                if abs(phi_pos2) < 45 or abs(phi_pos2 - 180) < 45:
                    data['angles_e'] = a2.tolist(); data['gains_e'] = gains2.tolist()
                    data['phi_label_e'] = phi_label2
                else:
                    data['angles_h'] = a2.tolist(); data['gains_h'] = gains2.tolist()
                    data['phi_label_h'] = phi_label2

        SESSION['data'] = data
        SESSION['plot_type'] = plot_type

        # Build preview
        fig = build_figure(plot_type, data, {})
        if fig is None: return jsonify({'error':'Could not build plot'}),500
        preview = fig_to_b64(fig, dpi=100)
        return jsonify({'ok': True, 'preview': preview, 'plot_type': plot_type})
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

def build_figure(plot_type, data, opts):
    if plot_type in ('s11','vswr','gain_freq','axial_ratio'):
        return plot_cartesian(plot_type, data, opts)
    elif plot_type == 'polar_e':
        return plot_2d_polar(data, opts, plane='e')
    elif plot_type == 'polar_h':
        return plot_2d_polar(data, opts, plane='h')
    elif plot_type == 'polar_combined':
        return plot_2d_polar(data, opts, plane='both')
    elif plot_type == 'polar_3d':
        return plot_3d_radiation(data, opts)
    return None

@app.route('/preview', methods=['POST'])
def preview():
    if 'data' not in SESSION: return jsonify({'error':'No data loaded'}),400
    try:
        opts = request.get_json() or {}
        fig = build_figure(SESSION['plot_type'], SESSION['data'], opts)
        if fig is None: return jsonify({'error':'Could not build plot'}),500
        return jsonify({'preview': fig_to_b64(fig, dpi=100)})
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/download', methods=['POST'])
def download():
    if 'data' not in SESSION: return jsonify({'error':'No data loaded'}),400
    try:
        body = request.get_json() or {}
        opts = body.get('opts', {})
        fmt  = body.get('format','png').lower()
        dpi  = int(opts.get('dpi', 200))
        fig = build_figure(SESSION['plot_type'], SESSION['data'], opts)
        if fig is None: return jsonify({'error':'Could not build plot'}),500

        mime_map = {'png':'image/png','jpg':'image/jpeg','jpeg':'image/jpeg',
                    'svg':'image/svg+xml','pdf':'application/pdf','eps':'application/postscript'}
        mime = mime_map.get(fmt,'image/png')
        actual_fmt = 'jpeg' if fmt in ('jpg','jpeg') else fmt

        buf = io.BytesIO()
        facecolor = fig.get_facecolor()
        if actual_fmt == 'jpeg':
            fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor=facecolor)
            buf.seek(0)
            try:
                from PIL import Image
                img = Image.open(buf).convert('RGB')
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=95)
            except:
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor=facecolor)
                fmt = 'png'; mime = 'image/png'; actual_fmt = 'png'
        else:
            fig.savefig(buf, format=actual_fmt, dpi=dpi, bbox_inches='tight', facecolor=facecolor)
        plt.close(fig)
        buf.seek(0)
        fname = f'{SESSION["plot_type"]}_plot.{fmt}'
        return send_file(buf, mimetype=mime, download_name=fname, as_attachment=True)
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


# ─── HTML ─────────────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Antenna Plot Generator</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#0e0e12;--surf:#16161c;--surf2:#1e1e28;--border:#2a2a35;--accent:#e63946;--accent2:#ff6b6b;--text:#f0f0f5;--muted:#888899;--ok:#2ecc71}
body{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100vh}
.app{display:grid;grid-template-columns:1fr;min-height:100vh}
.app.has-plot{grid-template-columns:400px 1fr}
header{text-align:center;padding:28px 20px 20px;border-bottom:1px solid var(--border)}
.logo{font-family:'Space Mono',monospace;font-size:10px;letter-spacing:4px;color:var(--accent);text-transform:uppercase;margin-bottom:8px}
h1{font-size:clamp(20px,3vw,34px);font-weight:600}
h1 span{color:var(--accent)}
.subtitle{color:var(--muted);font-size:13px;margin-top:5px}
.left{padding:20px;overflow-y:auto;border-right:1px solid var(--border);background:var(--surf)}
.sec-title{font-size:10px;letter-spacing:3px;text-transform:uppercase;color:var(--muted);font-family:'Space Mono',monospace;margin-bottom:8px;margin-top:4px}
.plot-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:14px}
.plot-btn{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:9px 5px;cursor:pointer;text-align:center;transition:all .2s;color:var(--muted);font-family:'DM Sans',sans-serif;font-size:11px;line-height:1.3}
.plot-btn .icon{font-size:16px;display:block;margin-bottom:3px}
.plot-btn:hover,.plot-btn.active{border-color:var(--accent);background:rgba(230,57,70,.12);color:var(--text)}
.upload-area{border:2px dashed var(--border);border-radius:10px;padding:16px;text-align:center;cursor:pointer;transition:all .2s;position:relative;margin-bottom:8px}
.upload-area:hover,.upload-area.dragover{border-color:var(--accent);background:rgba(230,57,70,.05)}
.upload-area input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.upload-icon{font-size:24px;margin-bottom:5px}
.upload-text{font-size:12px;color:var(--muted)}
.upload-text strong{color:var(--text)}
.fname{margin-top:4px;font-size:10px;color:var(--accent2);font-family:'Space Mono',monospace;word-break:break-all}
.btn{width:100%;padding:11px;background:var(--accent);color:white;border:none;border-radius:8px;font-size:13px;font-weight:600;font-family:'DM Sans',sans-serif;cursor:pointer;transition:all .2s;margin-bottom:7px}
.btn:hover{background:var(--accent2);transform:translateY(-1px)}
.btn:disabled{opacity:.4;cursor:not-allowed;transform:none}
.btn.sec{background:var(--surf2);border:1px solid var(--border);color:var(--text)}
.btn.sec:hover{border-color:var(--accent);background:rgba(230,57,70,.1)}
.btn.ok{background:#1a7a3a}.btn.ok:hover{background:#2ecc71}
.editor{display:none;margin-top:14px}.editor.show{display:block}
.row{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:7px}
.row.full{grid-template-columns:1fr}
label{font-size:11px;color:var(--muted);display:block;margin-bottom:2px}
input[type=text],input[type=number],select{width:100%;background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:6px 9px;color:var(--text);font-family:'DM Sans',sans-serif;font-size:12px;outline:none;transition:border .2s}
input[type=text]:focus,input[type=number]:focus,select:focus{border-color:var(--accent)}
input[type=color]{width:100%;height:32px;background:var(--bg);border:1px solid var(--border);border-radius:6px;cursor:pointer;padding:2px}
.toggle-row{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px}
.toggle-row label{margin-bottom:0;font-size:12px;color:var(--text)}
.toggle{position:relative;width:34px;height:18px;flex-shrink:0}
.toggle input{opacity:0;width:0;height:0}
.slider{position:absolute;cursor:pointer;inset:0;background:var(--border);border-radius:20px;transition:.3s}
.slider:before{content:'';position:absolute;height:12px;width:12px;left:3px;bottom:3px;background:white;border-radius:50%;transition:.3s}
input:checked+.slider{background:var(--accent)}
input:checked+.slider:before{transform:translateX(16px)}
.divider{height:1px;background:var(--border);margin:12px 0}
.fmt-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin-bottom:8px}
.fmt-btn{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:7px 4px;cursor:pointer;text-align:center;color:var(--muted);font-size:11px;font-family:'DM Sans',sans-serif;transition:all .2s}
.fmt-btn:hover,.fmt-btn.active{border-color:var(--ok);background:rgba(46,204,113,.12);color:var(--text)}
.right{display:flex;flex-direction:column;align-items:center;justify-content:flex-start;padding:28px;background:var(--bg)}
.preview-area{width:100%;max-width:720px}
.preview-label{font-size:10px;letter-spacing:3px;text-transform:uppercase;color:var(--muted);font-family:'Space Mono',monospace;margin-bottom:10px;text-align:center}
.preview-img{width:100%;border-radius:10px;border:1px solid var(--border);background:white;display:none}
.preview-img.show{display:block}
.placeholder{width:100%;aspect-ratio:8.5/7;border:2px dashed var(--border);border-radius:10px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--muted);font-size:13px;gap:8px}
.placeholder.hide{display:none}
.spinner{display:none;text-align:center;padding:40px;color:var(--muted)}.spinner.show{display:block}
.sp{width:32px;height:32px;border:3px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 10px}
@keyframes spin{to{transform:rotate(360deg)}}
.sbar{margin-top:8px;padding:9px 12px;border-radius:7px;font-size:12px;display:none}
.sbar.err{display:block;background:rgba(230,57,70,.1);border:1px solid var(--accent);color:var(--accent2)}
.sbar.ok{display:block;background:rgba(46,204,113,.1);border:1px solid var(--ok);color:var(--ok)}
.badge{display:inline-block;background:rgba(230,57,70,.15);color:var(--accent2);border-radius:4px;padding:1px 6px;font-size:10px;margin-left:4px;font-family:'Space Mono',monospace}
@media(max-width:768px){.app.has-plot{grid-template-columns:1fr}.right{padding:16px}}
</style>
</head>
<body>
<header>
  <div class="logo">📡 Antenna Tools</div>
  <h1>Antenna <span>Plot</span> Generator</h1>
  <p class="subtitle">Upload · Customise · Export — no Origin, no MATLAB</p>
</header>
<div class="app" id="app">
<div class="left" id="leftPanel">

  <div class="sec-title" style="margin-top:8px">1 · Plot Type</div>
  <div class="plot-grid" id="plotTypes">
    <button class="plot-btn active" data-value="s11"><span class="icon">📉</span>S11</button>
    <button class="plot-btn" data-value="vswr"><span class="icon">📈</span>VSWR</button>
    <button class="plot-btn" data-value="gain_freq"><span class="icon">📡</span>Gain vs Freq</button>
    <button class="plot-btn" data-value="axial_ratio"><span class="icon">🔄</span>Axial Ratio</button>
    <button class="plot-btn" data-value="polar_e"><span class="icon">🔴</span>E-Plane 2D</button>
    <button class="plot-btn" data-value="polar_h"><span class="icon">⚫</span>H-Plane 2D</button>
    <button class="plot-btn" data-value="polar_combined"><span class="icon">🎯</span>E+H Combined</button>
    <button class="plot-btn" data-value="polar_3d"><span class="icon">🌐</span>3D Pattern</button>
  </div>

  <div class="sec-title">2 · Upload Data</div>
  <div class="upload-area" id="uploadArea">
    <input type="file" id="fileInput" accept=".txt,.csv,.dat"/>
    <div class="upload-icon">📂</div>
    <div class="upload-text"><strong>Click to upload</strong> or drag & drop</div>
    <div class="fname" id="fileName"></div>
  </div>

  <div id="file2Wrap" style="display:none">
    <div class="upload-area" id="uploadArea2">
      <input type="file" id="fileInput2" accept=".txt,.csv,.dat"/>
      <div class="upload-icon">📂</div>
      <div class="upload-text"><strong>2nd file</strong> (other plane)</div>
      <div class="fname" id="fileName2"></div>
    </div>
  </div>

  <button class="btn" id="generateBtn">⚡ Generate Plot</button>

  <!-- Editor -->
  <div class="editor" id="editor">
    <div class="divider"></div>
    <div class="sec-title">3 · Customise</div>

    <!-- Line -->
    <div class="sec-title" style="margin-top:6px;font-size:9px">LINE</div>
    <div class="row">
      <div><label>Color</label><input type="color" id="line_color" value="#cc0000"/></div>
      <div><label>Width</label><input type="number" id="line_width" value="3.0" min="0.5" max="10" step="0.5"/></div>
    </div>
    <div class="row">
      <div><label>Style</label>
        <select id="line_style">
          <option value="solid">Solid</option><option value="dashed">Dashed</option>
          <option value="dotted">Dotted</option><option value="dashdot">Dash-dot</option>
        </select>
      </div>
      <div id="markerColorWrap"><label>Marker Color</label><input type="color" id="marker_color" value="#cc0000"/></div>
    </div>
    <div class="toggle-row" id="markerToggleRow">
      <label>Show Markers</label>
      <label class="toggle"><input type="checkbox" id="show_markers"/><span class="slider"></span></label>
    </div>

    <!-- E+H combined colors -->
    <div id="ehColors" style="display:none">
      <div class="row">
        <div><label>E-plane Color</label><input type="color" id="e_plane_color" value="#cc0000"/></div>
        <div><label>H-plane Color</label><input type="color" id="h_plane_color" value="#222222"/></div>
      </div>
      <div class="row">
        <div><label>E-plane Label</label><input type="text" id="legend_label_e" value="E-plane (Phi=0°)"/></div>
        <div><label>H-plane Label</label><input type="text" id="legend_label_h" value="H-plane (Phi=90°)"/></div>
      </div>
    </div>

    <!-- 3D options -->
    <div id="opts3d" style="display:none">
      <div class="row">
        <div><label>Colormap</label>
          <select id="colormap">
            <option value="jet">Jet</option><option value="rainbow">Rainbow</option>
            <option value="plasma">Plasma</option><option value="viridis">Viridis</option>
            <option value="hot">Hot</option><option value="coolwarm">Coolwarm</option>
            <option value="turbo">Turbo</option>
          </select>
        </div>
        <div><label>Background</label><input type="color" id="bg_3d" value="#1a1a2e"/></div>
      </div>
      <div class="row">
        <div><label>Elevation °</label><input type="number" id="elev" value="25" min="-90" max="90"/></div>
        <div><label>Azimuth °</label><input type="number" id="azim" value="45" min="0" max="360"/></div>
      </div>
      <div class="row">
        <div><label>Surface Alpha</label><input type="number" id="surface_alpha" value="0.93" min="0.1" max="1" step="0.05"/></div>
      </div>
    </div>

    <div class="divider"></div>
    <!-- Axes -->
    <div class="sec-title" style="font-size:9px">AXES & RANGE</div>
    <div class="row">
      <div><label>X Min</label><input type="text" id="x_min" placeholder="auto"/></div>
      <div><label>X Max</label><input type="text" id="x_max" placeholder="auto"/></div>
    </div>
    <div class="row">
      <div><label>Y / R Min</label><input type="text" id="y_min" placeholder="auto"/></div>
      <div><label>Y / R Max</label><input type="text" id="y_max" placeholder="auto"/></div>
    </div>
    <div class="row full"><div><label>X Label</label><input type="text" id="x_label" value="Frequency (MHz)"/></div></div>
    <div class="row full"><div><label>Y Label</label><input type="text" id="y_label" placeholder="auto"/></div></div>
    <div class="row full"><div><label>Title</label><input type="text" id="title" placeholder="Leave blank for none"/></div></div>

    <div class="divider"></div>
    <!-- Legend -->
    <div class="sec-title" style="font-size:9px">LEGEND</div>
    <div class="row full"><div><label>Label</label><input type="text" id="legend_label" placeholder="auto"/></div></div>
    <div class="row full"><div><label>Position</label>
      <select id="legend_pos">
        <option value="auto">Auto</option><option value="upper_left">Upper Left</option>
        <option value="upper_right">Upper Right</option><option value="lower_left">Lower Left</option>
        <option value="lower_right">Lower Right</option><option value="center">Centre</option>
      </select>
    </div></div>

    <div class="divider"></div>
    <!-- Font -->
    <div class="sec-title" style="font-size:9px">FONT</div>
    <div class="row">
      <div><label>Family</label>
        <select id="font_family">
          <option value="DejaVu Sans">DejaVu Sans</option><option value="Arial">Arial</option>
          <option value="Times New Roman">Times New Roman</option>
          <option value="Courier New">Courier New</option><option value="Helvetica">Helvetica</option>
        </select>
      </div>
      <div><label>Label Size</label><input type="number" id="font_size_label" value="17" min="8" max="30"/></div>
    </div>
    <div class="row">
      <div><label>Tick Size</label><input type="number" id="font_size_tick" value="13" min="6" max="24"/></div>
      <div><label>Legend Size</label><input type="number" id="font_size_legend" value="13" min="6" max="24"/></div>
    </div>

    <div class="divider"></div>
    <!-- Appearance -->
    <div class="sec-title" style="font-size:9px">APPEARANCE</div>
    <div class="row">
      <div><label>Background</label><input type="color" id="bg_color" value="#ffffff"/></div>
      <div><label>Spine Width</label><input type="number" id="spine_width" value="2.5" min="0.5" max="6" step="0.5"/></div>
    </div>
    <div class="row">
      <div><label>Tick Direction</label>
        <select id="tick_direction">
          <option value="in">Inward</option><option value="out">Outward</option><option value="inout">Both</option>
        </select>
      </div>
      <div><label>Fig Width (in)</label><input type="number" id="fig_width" value="8.5" min="4" max="16" step="0.5"/></div>
    </div>
    <div class="row">
      <div><label>Fig Height (in)</label><input type="number" id="fig_height" value="7.0" min="3" max="14" step="0.5"/></div>
      <div><label>Export DPI</label>
        <select id="dpi"><option value="150">150</option><option value="200" selected>200</option><option value="300">300 (print)</option></select>
      </div>
    </div>
    <div class="toggle-row">
      <label>Show Grid</label>
      <label class="toggle"><input type="checkbox" id="show_grid"/><span class="slider"></span></label>
    </div>
    <div class="toggle-row">
      <label>Show Minor Ticks</label>
      <label class="toggle"><input type="checkbox" id="show_minor_ticks" checked/><span class="slider"></span></label>
    </div>
    <div class="toggle-row" id="row3db">
      <label>Show 3 dB Line</label>
      <label class="toggle"><input type="checkbox" id="show_3db" checked/><span class="slider"></span></label>
    </div>
    <div class="row" id="refColorRow"><div><label>3 dB Line Color</label><input type="color" id="ref_line_color" value="#000000"/></div></div>

    <div class="divider"></div>
    <!-- Export format -->
    <div class="sec-title" style="font-size:9px">EXPORT FORMAT</div>
    <div class="fmt-grid" id="fmtGrid">
      <button class="fmt-btn active" data-fmt="png">PNG</button>
      <button class="fmt-btn" data-fmt="jpg">JPG</button>
      <button class="fmt-btn" data-fmt="svg">SVG</button>
      <button class="fmt-btn" data-fmt="pdf">PDF</button>
      <button class="fmt-btn" data-fmt="eps">EPS</button>
    </div>

    <button class="btn sec" id="previewBtn">🔄 Update Preview</button>
    <button class="btn ok" id="downloadBtn">⬇️ Download</button>
  </div>
</div>

<!-- RIGHT -->
<div class="right" id="rightPanel" style="display:none">
  <div class="preview-area">
    <div class="preview-label">Live Preview</div>
    <div class="placeholder" id="placeholder"><span style="font-size:44px">📊</span><span>Your plot will appear here</span></div>
    <div class="spinner" id="spinner"><div class="sp"></div>Rendering…</div>
    <img class="preview-img" id="previewImg" alt="Plot preview"/>
    <div class="sbar" id="sbar"></div>
  </div>
</div>
</div>

<script>
const $ = id => document.getElementById(id);
let plotType = 's11';
let exportFmt = 'png';

// Plot type buttons
document.querySelectorAll('.plot-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.plot-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    plotType = btn.dataset.value;
    updateUI();
  });
});

function updateUI() {
  const isPolar = plotType.startsWith('polar');
  const is3d = plotType === 'polar_3d';
  const isCombined = plotType === 'polar_combined';
  const isCartesian = !isPolar;
  $('file2Wrap').style.display = isCombined ? 'block' : 'none';
  $('opts3d').style.display = is3d ? 'block' : 'none';
  $('ehColors').style.display = isCombined ? 'block' : 'none';
  $('markerToggleRow').style.display = isCartesian ? 'flex' : 'none';
  $('row3db').style.display = plotType==='axial_ratio' ? 'flex' : 'none';
  $('refColorRow').style.display = plotType==='axial_ratio' ? 'grid' : 'none';
  $('x_min').parentElement.parentElement.style.display = isCartesian ? 'grid' : 'none';
  $('x_label').parentElement.parentElement.style.display = isCartesian ? 'grid' : 'none';
  $('y_label').parentElement.parentElement.style.display = isCartesian ? 'grid' : 'none';
}
updateUI();

// Format buttons
document.querySelectorAll('.fmt-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.fmt-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    exportFmt = btn.dataset.fmt;
  });
});

// File inputs
$('fileInput').addEventListener('change', () => { $('fileName').textContent = $('fileInput').files[0]?.name||''; });
$('fileInput2').addEventListener('change', () => { $('fileName2').textContent = $('fileInput2').files[0]?.name||''; });

['uploadArea','uploadArea2'].forEach(id => {
  const el = $(id);
  if(!el) return;
  el.addEventListener('dragover', e=>{e.preventDefault();el.classList.add('dragover');});
  el.addEventListener('dragleave',()=>el.classList.remove('dragover'));
  el.addEventListener('drop',()=>el.classList.remove('dragover'));
});

function getOpts() {
  const ids = ['line_color','line_width','line_style','bg_color','bg_3d','font_family',
    'font_size_label','font_size_tick','font_size_legend','legend_label','x_label',
    'y_label','title','legend_pos','x_min','x_max','y_min','y_max',
    'tick_direction','spine_width','dpi','fig_width','fig_height',
    'marker_color','e_plane_color','h_plane_color','legend_label_e','legend_label_h',
    'colormap','elev','azim','surface_alpha','ref_line_color'];
  const opts = {};
  ids.forEach(id => { const el=$(id); if(el) opts[id]=el.value; });
  opts.show_grid=$('show_grid').checked?'true':'false';
  opts.show_minor_ticks=$('show_minor_ticks').checked?'true':'false';
  opts.show_markers=$('show_markers').checked?'true':'false';
  opts.show_3db=$('show_3db').checked?'true':'false';
  return opts;
}

function setStatus(msg,type){const b=$('sbar');b.textContent=msg;b.className='sbar '+type;}
function showPreview(b64){
  $('spinner').classList.remove('show');$('placeholder').classList.add('hide');
  const img=$('previewImg');img.src='data:image/png;base64,'+b64;img.classList.add('show');
}

$('generateBtn').addEventListener('click', async()=>{
  const file=$('fileInput').files[0];
  if(!file){alert('Please select a file!');return;}
  $('generateBtn').disabled=true;
  $('rightPanel').style.display='flex';
  $('app').classList.add('has-plot');
  $('placeholder').classList.remove('hide');$('previewImg').classList.remove('show');
  $('spinner').classList.add('show');setStatus('','');
  const fd=new FormData();
  fd.append('plot_type',plotType);
  fd.append('datafile',file);
  const f2=$('fileInput2').files[0];
  if(f2) fd.append('datafile2',f2);
  try{
    const res=await fetch('/upload',{method:'POST',body:fd});
    const json=await res.json();
    if(json.error)throw new Error(json.error);
    showPreview(json.preview);
    $('editor').classList.add('show');
    setStatus('✅ Plot ready — customise and download!','ok');
  }catch(e){$('spinner').classList.remove('show');setStatus('❌ '+e.message,'err');}
  finally{$('generateBtn').disabled=false;}
});

$('previewBtn').addEventListener('click', async()=>{
  $('previewBtn').disabled=true;$('spinner').classList.add('show');$('previewImg').classList.remove('show');setStatus('','');
  try{
    const res=await fetch('/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(getOpts())});
    const json=await res.json();
    if(json.error)throw new Error(json.error);
    showPreview(json.preview);setStatus('✅ Preview updated','ok');
  }catch(e){$('spinner').classList.remove('show');setStatus('❌ '+e.message,'err');}
  finally{$('previewBtn').disabled=false;}
});

$('downloadBtn').addEventListener('click', async()=>{
  $('downloadBtn').disabled=true;setStatus('⏳ Rendering…','ok');
  try{
    const body={opts:getOpts(),format:exportFmt};
    const res=await fetch('/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!res.ok){const j=await res.json();throw new Error(j.error);}
    const blob=await res.blob();
    const url=URL.createObjectURL(blob);
    const a=document.createElement('a');a.href=url;a.download=plotType+'_plot.'+exportFmt;a.click();
    URL.revokeObjectURL(url);setStatus('✅ Downloaded as .'+exportFmt.toUpperCase(),'ok');
  }catch(e){setStatus('❌ '+e.message,'err');}
  finally{$('downloadBtn').disabled=false;}
});
</script>
</body>
</html>"""

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
