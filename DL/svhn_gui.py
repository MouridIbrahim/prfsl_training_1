"""
SVHN Digit Classifier - GUI Application (Fixed Version)
Run: python svhn_gui.py
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

try:
    from PIL import Image, ImageTk, ImageOps, ImageDraw
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import numpy as np
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip',
                           'install', 'torch', 'torchvision', 'pillow', 'numpy'])
    from PIL import Image, ImageTk, ImageOps, ImageDraw
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import numpy as np

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ── Colours ──────────────────────────────────────────────────
BG      = '#0F1117'
SURFACE = '#1A1D27'
CARD    = '#22263A'
ACCENT  = '#4F8EF7'
ACCENT2 = '#7C5CBF'
SUCCESS = '#2ECC71'
WARNING = '#F39C12'
DANGER  = '#E74C3C'
TEXT    = '#E8EAF0'
SUBTEXT = '#8B90A8'
WHITE   = '#FFFFFF'
BAR_COLS = ['#4F8EF7','#7C5CBF','#E74C3C','#F39C12','#2ECC71',
            '#1ABC9C','#E67E22','#9B59B6','#3498DB','#27AE60']


# ── CNN Model ────────────────────────────────────────────────
class SVHN_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2))
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2))
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 128),     nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.conv_block3(self.conv_block2(self.conv_block1(x))))


# ── Main App ─────────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('SVHN Digit Classifier')
        self.configure(bg=BG)
        self.resizable(True, True)

        self.model     = None
        self.img_path  = None
        self.photo_ref = None
        self.device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970))])

        self._build()
        self.update_idletasks()
        w, h = 1050, 720
        x = (self.winfo_screenwidth()  - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f'{w}x{h}+{x}+{y}')
        self._try_autoload()

    # ── Layout ───────────────────────────────────────────────
    def _build(self):
        self._build_header()
        self._build_body()
        self._build_statusbar()

    def _build_header(self):
        hdr = tk.Frame(self, bg=SURFACE, height=60)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)

        tk.Label(hdr, text='SVHN Digit Classifier',
                 font=('Helvetica', 20, 'bold'),
                 bg=SURFACE, fg=WHITE).pack(side='left', padx=20, pady=10)

        self.dev_lbl = tk.Label(hdr,
            text=f'Device: {str(self.device).upper()}',
            font=('Helvetica', 10), bg=SURFACE, fg=SUBTEXT)
        self.dev_lbl.pack(side='right', padx=20)

        self.model_lbl = tk.Label(hdr, text='● Model not loaded',
            font=('Helvetica', 10, 'bold'), bg=SURFACE, fg=DANGER)
        self.model_lbl.pack(side='right', padx=10)

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill='both', expand=True, padx=16, pady=12)

        # ── LEFT column ──────────────────────────────────────
        left = tk.Frame(body, bg=BG, width=400)
        left.pack(side='left', fill='y', padx=(0, 12))
        left.pack_propagate(False)

        # -- Model buttons --
        tk.Label(left, text='Model', font=('Helvetica', 11, 'bold'),
                 bg=BG, fg=SUBTEXT, anchor='w').pack(fill='x')
        tk.Frame(left, bg=ACCENT, height=1).pack(fill='x', pady=(2,8))

        row1 = tk.Frame(left, bg=BG)
        row1.pack(fill='x', pady=(0,10))
        tk.Button(row1, text='Load Model (.pth)',
                  command=self._load_model,
                  bg=ACCENT, fg=WHITE, relief='flat',
                  font=('Helvetica', 10, 'bold'),
                  padx=12, pady=7, cursor='hand2').pack(side='left', padx=(0,8))
        tk.Button(row1, text='Auto-load',
                  command=self._try_autoload,
                  bg=ACCENT2, fg=WHITE, relief='flat',
                  font=('Helvetica', 10, 'bold'),
                  padx=12, pady=7, cursor='hand2').pack(side='left')

        # -- Image label --
        tk.Label(left, text='Input Image', font=('Helvetica', 11, 'bold'),
                 bg=BG, fg=SUBTEXT, anchor='w').pack(fill='x')
        tk.Frame(left, bg=ACCENT, height=1).pack(fill='x', pady=(2,8))

        # -- Image canvas --
        cf = tk.Frame(left, bg=ACCENT, padx=2, pady=2)
        cf.pack()
        self.canvas = tk.Canvas(cf, width=300, height=300,
                                bg='#13151F', highlightthickness=0,
                                cursor='hand2')
        self.canvas.pack()
        self.canvas.bind('<Button-1>', lambda e: self._pick_image())
        self._draw_placeholder()

        # -- Image buttons --
        row2 = tk.Frame(left, bg=BG)
        row2.pack(fill='x', pady=8)
        tk.Button(row2, text='Browse Image',
                  command=self._pick_image,
                  bg=ACCENT, fg=WHITE, relief='flat',
                  font=('Helvetica', 10, 'bold'),
                  padx=12, pady=7, cursor='hand2').pack(side='left', padx=(0,8))
        tk.Button(row2, text='Draw Digit',
                  command=self._open_draw,
                  bg=ACCENT2, fg=WHITE, relief='flat',
                  font=('Helvetica', 10, 'bold'),
                  padx=12, pady=7, cursor='hand2').pack(side='left')

        # -- Predict button --
        self.pred_btn = tk.Button(left, text='PREDICT',
            command=self._predict, bg=SUCCESS, fg=WHITE,
            font=('Helvetica', 14, 'bold'), relief='flat',
            padx=10, pady=12, cursor='hand2')
        self.pred_btn.pack(fill='x', pady=6)

        # ── RIGHT column ─────────────────────────────────────
        right = tk.Frame(body, bg=BG)
        right.pack(side='left', fill='both', expand=True)

        # -- Result --
        tk.Label(right, text='Prediction Result',
                 font=('Helvetica', 11, 'bold'),
                 bg=BG, fg=SUBTEXT, anchor='w').pack(fill='x')
        tk.Frame(right, bg=ACCENT, height=1).pack(fill='x', pady=(2,8))

        res_box = tk.Frame(right, bg=CARD, pady=10)
        res_box.pack(fill='x', pady=(0,12))

        self.digit_lbl = tk.Label(res_box, text='?',
            font=('Helvetica', 80, 'bold'), bg=CARD, fg=ACCENT)
        self.digit_lbl.pack()

        self.conf_lbl = tk.Label(res_box, text='Confidence: —',
            font=('Helvetica', 13), bg=CARD, fg=TEXT)
        self.conf_lbl.pack()

        self.sub_lbl = tk.Label(res_box,
            text='Load model & image, then click Predict',
            font=('Helvetica', 9), bg=CARD, fg=SUBTEXT)
        self.sub_lbl.pack(pady=(2,8))

        # -- Bar chart --
        tk.Label(right, text='Class Probabilities (0-9)',
                 font=('Helvetica', 11, 'bold'),
                 bg=BG, fg=SUBTEXT, anchor='w').pack(fill='x')
        tk.Frame(right, bg=ACCENT, height=1).pack(fill='x', pady=(2,8))

        chart_frame = tk.Frame(right, bg=CARD)
        chart_frame.pack(fill='both', expand=True)

        self.bar_cv = tk.Canvas(chart_frame, bg=CARD, highlightthickness=0)
        self.bar_cv.pack(fill='both', expand=True, padx=6, pady=6)
        self.bar_cv.bind('<Configure>', lambda e: self._draw_empty_bars())

    def _build_statusbar(self):
        self.status_var = tk.StringVar(value='Ready. Load a model and select an image.')
        tk.Label(self, textvariable=self.status_var,
                 font=('Helvetica', 9), bg=SURFACE,
                 fg=SUBTEXT, anchor='w', padx=12, pady=5
                 ).pack(fill='x', side='bottom')

    # ── Canvas helpers ────────────────────────────────────────
    def _draw_placeholder(self):
        self.canvas.delete('all')
        self.canvas.create_rectangle(0, 0, 300, 300, fill='#13151F', outline='')
        self.canvas.create_text(150, 130, text='[  ]',
                                font=('Helvetica', 40), fill='#2A2D40')
        self.canvas.create_text(150, 195,
                                text='Click here or Browse Image',
                                font=('Helvetica', 10), fill='#3A3E55')
        self.canvas.create_text(150, 215,
                                text='Supports JPG, PNG, BMP',
                                font=('Helvetica', 9), fill='#2A2D40')

    def _draw_empty_bars(self):
        self.bar_cv.delete('all')
        self.bar_cv.update_idletasks()
        W = self.bar_cv.winfo_width()
        H = self.bar_cv.winfo_height()
        if W < 10 or H < 10:
            return
        bw  = max(18, (W - 30) // 10 - 4)
        gap = (W - 20) // 10
        for i in range(10):
            x = 10 + i * gap
            self.bar_cv.create_rectangle(x, H-35, x+bw, 10,
                                         fill='#1E2235', outline='')
            self.bar_cv.create_text(x+bw//2, H-18, text=str(i),
                                    font=('Helvetica', 9), fill=SUBTEXT)

    # ── Model ─────────────────────────────────────────────────
    def _try_autoload(self):
        for path in ['svhn_cnn_model.pth',
                     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'svhn_cnn_model.pth')]:
            if os.path.exists(path):
                self._load_model_path(path)
                return

    def _load_model(self):
        path = filedialog.askopenfilename(
            title='Select model (.pth)',
            filetypes=[('PyTorch model','*.pth'),('All','*.*')])
        if path:
            self._load_model_path(path)

    def _load_model_path(self, path):
        try:
            m = SVHN_CNN()
            m.load_state_dict(torch.load(path, map_location=self.device))
            m.to(self.device).eval()
            self.model = m
            self.model_lbl.config(text='● Model loaded', fg=SUCCESS)
            self._set_status(f'Model loaded from: {os.path.basename(path)}')
        except Exception as e:
            messagebox.showerror('Model Error', str(e))

    # ── Image ─────────────────────────────────────────────────
    def _pick_image(self):
        path = filedialog.askopenfilename(
            title='Select image',
            filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.webp'),
                       ('All','*.*')])
        if path:
            self._show_image(path)

    def _show_image(self, path):
        self.img_path = path
        img = Image.open(path).convert('RGB')
        img_fit = ImageOps.fit(img, (296, 296), Image.LANCZOS)
        self.photo_ref = ImageTk.PhotoImage(img_fit)
        self.canvas.delete('all')
        self.canvas.create_image(2, 2, anchor='nw', image=self.photo_ref)
        self._set_status(f'Image loaded: {os.path.basename(path)}')

    # ── Draw window ───────────────────────────────────────────
    def _open_draw(self):
        DrawWin(self)

    # ── Predict ───────────────────────────────────────────────
    def _predict(self):
        if not self.model:
            messagebox.showwarning('No Model', 'Please load a model first.')
            return
        if not self.img_path:
            messagebox.showwarning('No Image', 'Please select an image first.')
            return
        self.pred_btn.config(state='disabled', text='Predicting...')
        self._set_status('Running inference...')
        threading.Thread(target=self._infer, daemon=True).start()

    def _infer(self):
        try:
            img    = Image.open(self.img_path).convert('RGB')
            tensor = self.transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(tensor), 1).squeeze().cpu().numpy()
            pred = int(np.argmax(probs))
            conf = float(probs[pred]) * 100
            self.after(0, lambda: self._show_result(pred, conf, probs))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror('Error', str(e)))
        finally:
            self.after(0, lambda: self.pred_btn.config(
                state='normal', text='PREDICT'))

    def _show_result(self, pred, conf, probs):
        color = SUCCESS if conf > 70 else WARNING
        self.digit_lbl.config(text=str(pred), fg=color)
        self.conf_lbl.config(text=f'Confidence: {conf:.1f}%')
        second = int(np.argsort(probs)[-2])
        self.sub_lbl.config(
            text=f'2nd guess: {second}  ({probs[second]*100:.1f}%)',
            fg=SUBTEXT)
        self._draw_bars(probs, pred)
        self._set_status(f'Predicted digit: {pred}   |   Confidence: {conf:.1f}%')

    def _draw_bars(self, probs, pred):
        self.bar_cv.delete('all')
        self.bar_cv.update_idletasks()
        W = self.bar_cv.winfo_width()
        H = self.bar_cv.winfo_height()
        if W < 10 or H < 10:
            return
        max_h = H - 55
        bw    = max(18, (W - 30) // 10 - 4)
        gap   = (W - 20) // 10

        for i in range(10):
            x     = 10 + i * gap
            bar_h = int(probs[i] * max_h)
            color = SUCCESS if i == pred else BAR_COLS[i]
            y_top = H - 35 - bar_h

            self.bar_cv.create_rectangle(x, H-35, x+bw, H-35-max_h,
                                         fill='#1E2235', outline='')
            if bar_h > 0:
                self.bar_cv.create_rectangle(x, y_top, x+bw, H-35,
                                             fill=color, outline='')
            self.bar_cv.create_text(x+bw//2, H-18, text=str(i),
                                    font=('Helvetica', 9, 'bold'),
                                    fill=WHITE if i == pred else SUBTEXT)
            if probs[i] > 0.02:
                self.bar_cv.create_text(x+bw//2, max(y_top-10, 8),
                                        text=f'{probs[i]*100:.0f}%',
                                        font=('Helvetica', 7), fill=TEXT)

    def _set_status(self, msg):
        self.status_var.set(msg)


# ── Draw Window ──────────────────────────────────────────────
class DrawWin(tk.Toplevel):
    SIZE = 300
    LW   = 18

    def __init__(self, master: App):
        super().__init__(master)
        self.app   = master
        self.title('Draw a Digit')
        self.configure(bg=BG)
        self.resizable(False, False)
        self._pil  = Image.new('RGB', (self.SIZE, self.SIZE), 'black')
        self._draw = ImageDraw.Draw(self._pil)
        self._last = None
        self._tmp  = '_drawn.png'
        self._build()

    def _build(self):
        tk.Label(self, text='Draw a digit (0-9)',
                 font=('Helvetica', 12, 'bold'),
                 bg=BG, fg=TEXT).pack(pady=(14, 6))

        frame = tk.Frame(self, bg=ACCENT, padx=2, pady=2)
        frame.pack()
        self.cv = tk.Canvas(frame, width=self.SIZE, height=self.SIZE,
                            bg='black', cursor='crosshair',
                            highlightthickness=0)
        self.cv.pack()
        self.cv.bind('<B1-Motion>',       self._paint)
        self.cv.bind('<ButtonPress-1>',   lambda e: setattr(self,'_last',(e.x,e.y)))
        self.cv.bind('<ButtonRelease-1>', lambda e: setattr(self,'_last',None))

        row = tk.Frame(self, bg=BG)
        row.pack(pady=14)
        tk.Button(row, text='Clear', command=self._clear,
                  bg=DANGER, fg=WHITE, font=('Helvetica', 10, 'bold'),
                  relief='flat', padx=16, pady=7,
                  cursor='hand2').pack(side='left', padx=8)
        tk.Button(row, text='Predict This', command=self._send,
                  bg=SUCCESS, fg=WHITE, font=('Helvetica', 10, 'bold'),
                  relief='flat', padx=16, pady=7,
                  cursor='hand2').pack(side='left', padx=8)

    def _paint(self, e):
        if self._last:
            lx, ly = self._last
            r = self.LW // 2
            self.cv.create_oval(e.x-r, e.y-r, e.x+r, e.y+r,
                                fill='white', outline='white')
            self.cv.create_line(lx, ly, e.x, e.y, fill='white',
                                width=self.LW, capstyle='round', smooth=True)
            self._draw.ellipse([e.x-r, e.y-r, e.x+r, e.y+r], fill='white')
            self._draw.line([lx, ly, e.x, e.y], fill='white', width=self.LW)
        self._last = (e.x, e.y)

    def _clear(self):
        self.cv.delete('all')
        self._pil  = Image.new('RGB', (self.SIZE, self.SIZE), 'black')
        self._draw = ImageDraw.Draw(self._pil)
        self._last = None

    def _send(self):
        self._pil.save(self._tmp)
        self.app._show_image(self._tmp)
        self.app._predict()
        self.destroy()


# ── Entry ────────────────────────────────────────────────────
if __name__ == '__main__':
    app = App()
    app.mainloop()