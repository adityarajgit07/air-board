# AirBoard – Air Gesture Drawing Studio

**Made by Aditya**

AirBoard is a real-time, browser-based virtual drawing studio powered by **MediaPipe Tasks Vision (`HandLandmarker`)** and the **HTML5 Canvas API**. Draw mid-air using natural index-finger gestures with adaptive jitter filtering, GPU-accelerated hand tracking, undo/redo history, custom colors, and one-click PNG export.

---

## Project Structure

```text
AirBoard-Web/
│
├── index.html   # Studio dashboard layout, webcam preview, and dual-layer canvas
├── style.css    # Dark-navy responsive studio UI styling
├── app.js       # Pure ES module MediaPipe tracking, 1€ smoothing filter, and canvas engine
└── README.md    # Setup, local run, GitHub Pages deployment, and troubleshooting guide
```

---

## Features

- **Real-Time Air Gesture Tracking:** Raise your index finger (with middle, ring, and pinky fingers curled) to draw; lower your index finger or open your hand to pause and hover cleanly.
- **Adaptive One-Euro Pointer Smoothing:** Minimizes micro-jitter when drawing slow details while preserving near-zero lag during fast strokes.
- **Hardware-Accelerated Inference:** Automatically selects the **GPU (WebGL)** delegate for high-speed ~30 FPS tracking and falls back reliably to **CPU** if GPU acceleration is unavailable.
- **Complete Drawing Toolkit:** Adjustable brush size (`2px–48px`), preset palette, custom color picker, eraser mode, 30-step Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), clear canvas, and PNG export.
- **Non-Destructive Responsive Resizing:** Backed by a full-resolution `1920×1080` offscreen artboard buffer so resizing your browser window never loses or blurs existing strokes.

---

## Running Locally in Google Chrome

Because browsers require a secure context (`http://localhost` or `https://`) to access your webcam and load ES modules, serve the folder using either method below:

### Method 1 – VS Code Live Server (Recommended)
1. Open the `AirBoard-Web` folder in **Visual Studio Code**.
2. Install the **Live Server** extension (by Ritwick Dey).
3. Right-click `index.html` and select **Open with Live Server**.
4. Google Chrome will open `http://127.0.0.1:5500/index.html`.
5. Click **Start Camera** and allow webcam permission when prompted.

### Method 2 – Python Local HTTP Server
1. Open a terminal inside the `AirBoard-Web` folder.
2. Run:
   ```bash
   python -m http.server 8000
   ```
3. Open Google Chrome and navigate to:
   ```text
   http://localhost:8000
   ```

---

## Deploying to GitHub Pages

1. Open your GitHub repository: `https://github.com/adityarajgit07/airboard`
2. Upload `index.html`, `style.css`, `app.js`, and `README.md` directly to the **root** of the repository.
3. Commit the changes to the `main` branch.
4. Go to **Settings** → **Pages**.
5. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
6. Select branch **`main`** and folder **`/(root)`**, then click **Save**.
7. Wait 1–2 minutes for GitHub Pages to build. Your live HTTPS site will be available at:
   `https://adityarajgit07.github.io/airboard/`

---

## Troubleshooting

- **Camera Permission Denied:** Click the camera/lock icon in Chrome's address bar, reset or allow Camera permission, and click **Start Camera**.
- **Camera Not Found / In Use:** Ensure no other app (Zoom, Microsoft Teams, OBS, Discord) is locking your webcam, and check **Windows Settings → Privacy & security → Camera**.
- **MediaPipe Library / Model Failed to Load:** Ensure an active internet connection on first launch so Chrome can fetch `@mediapipe/tasks-vision` and `hand_landmarker.task`.
