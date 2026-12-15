# Squirrel Scanner app: build, share and put online

The app has one set of screens and two ways to run them:

| | Desktop app (.exe) | Online version |
|---|---|---|
| Who it's for | Anyone who can run programs on their PC | Locked-down laptops, quick demos |
| Files | Scans folders in place, nothing uploaded | People upload files; results come back as a download |
| Your own model / camera locations | Yes (Settings) | Fixed by you when you publish it |
| Speed | The PC's own processor (and graphics card, see below) | The free server's 2 processors |

Both run your **.onnx** model with ONNX Runtime, so no PyTorch is needed and the app stays small.

---

## 1. Get the model

From your training run on Drive: `experiments/<run name>/artifacts/model_export/<model>.onnx`
(the notebook's "Model files" cell prints the exact path). Copy it into the `models` folder of the code.

Any `.onnx` in `models\` is built into the app, so it works straight away. You can also add or swap models later in the app's **Settings**.

---

## 2. Build the .exe (Windows, your personal laptop)

You need **Python 3.12 (64-bit) from python.org**.

1. Unzip the code, e.g. to `C:\squirrel-scanner`.
2. Copy your `.onnx` model into `C:\squirrel-scanner\models\`.
3. Double-click **`build_app_exe.bat`**. It:
   - makes a separate environment (`.venv-app`), so it won't touch your training setup;
   - installs what the app needs;
   - checks the app loads;
   - builds the app with PyInstaller.
   The first time takes 5–10 minutes.
4. When it says **Done**, open `dist\SquirrelScanner\` and double-click **`SquirrelScanner.exe`**.

The app opens in its own window. If that window component is missing on a PC, the app opens in the web browser instead, with a small "Squirrel Scanner is running" window you close to stop it.

### Sharing it with Purbeck

The build makes **one file to share: `dist\SquirrelScanner-Setup-1.1.0.exe`** (needs the free [Inno Setup](https://jrsoftware.org/isdl.php) (version 7 or 6) installed on the laptop you build on; without it you only get the `dist\SquirrelScanner` folder). The model is built in.

Staff double-click it, click through the usual Next / Install, and get **Squirrel Scanner in the Start menu** (and on the desktop if they tick it). No admin rights needed: it installs for the person only. It's removed from **Settings → Apps** like any other program.

- **Updating:** raise `APPVERSION` near the top of `build_app_exe.bat`, rebuild, and share the new setup file. Installing it replaces the old version; settings and results are kept.
- **"Windows protected your PC":** the installer isn't signed with a code-signing certificate. Click **More info → Run anyway**. On managed work laptops, IT may block unsigned programs entirely. For a wider roll-out, ask IT whether they can sign it or deploy it for you; otherwise use the online version.
- Their scans are saved next to their videos, in a **Squirrel Scanner results** folder (or wherever they choose under More options).
- Their settings are kept in `%APPDATA%\SquirrelScanner`.

### Faster scanning with a graphics card (optional)

In `requirements-app.txt`, replace `onnxruntime` with `onnxruntime-directml` and rebuild. The app then uses the PC's graphics card through DirectML when there is one, and the processor otherwise.

---

## 3. Put it online (Hugging Face Space, free)

**Try the online version on your own laptop first** (no account needed). In the code folder, with the build environment from step 2:
```
.venv-app\Scripts\activate
python -m app.server --web
```
Then open http://127.0.0.1:8765 in a browser. This is exactly what the Space will run: upload clips, scan, review, download. Press Ctrl+C in the window to stop it. (Without `--web` you get the desktop version in the browser instead.)

**Then put it online for others:**

1. Make a free account at huggingface.co.
2. With your `.onnx` in `models\`, run in the code folder:
   ```
   py -3.12 deploy\make_space.py
   ```
   This creates a `space_upload` folder.
3. On Hugging Face: **New → Space**, give it a name (e.g. `squirrel-scanner`), choose **Docker → Blank**, hardware **CPU basic (free)**, then **Create Space**.
4. In the Space, open **Files → Add file → Upload files**, drag in **everything inside `space_upload`** (the `app` and `models` folders, `Dockerfile`, `README.md`, `requirements-app.txt`), and commit.
5. It builds for a few minutes, then the app is live at `https://huggingface.co/spaces/<you>/squirrel-scanner`. Share that link.

Notes:
- **Who can see what:** each visitor only sees their own uploads and results. Everything is deleted after a day.
- **Limits:** uploads are limited to 500 MB at a time. The free server is slower than a laptop, so it's best for a demo with a few clips, not a whole season.
- **Waking up:** free Spaces go to sleep when unused, and the first visit after that takes a minute to wake up.
- **Updating the model:** run `make_space.py` again and upload the new `models` folder.

---

## 4. Using the app (what to show)

- **New scan.** Choose a folder (or upload files online), pick **Quick check**, **Find every sighting** or **Find and track**, then **Start scan**. **More options** has:
  - how careful it should be (Fewer false alarms / Balanced / Catch more);
  - saving clips;
  - sorting into folders;
  - other animals and people (needs MegaDetector, see below).
- **Scanning.** A live progress bar and a plain-English feed ("Red squirrel found in 0234.MP4 · seen at 0:12 · 91% sure"). **Show technical log** has the detail. You can pause or cancel; what's done is kept.
- **Results:**
  - **Playback with boxes that follow each squirrel**, a timeline with each sighting marked, and filters (Red squirrel / Grey squirrel / Needs a look / Empty).
  - **Yes / No / Not sure** on each sighting.
  - **Sort files** copies the files into folders; the originals stay put.
  - **Export for ArcGIS (CSV)** and **GeoJSON** give one row per sighting, with camera coordinates.
- **Summary and report.** The top of Results shows the totals and how long the scan took. **Report** makes a one-page summary (totals, each camera, squirrels by time of day and by day, a **detection record** for every sighting with its date and time, camera and location, file, time in the clip, confidence, review status and a snapshot, and the scan settings); it opens in your web browser, where **Print → Save as PDF** gives a PDF. Everything follows your Yes / No answers.
- **Dates and times** come from inside the video, where the camera recorded them (Bushnell MP4s and the Jeilin-chip AVI cameras do). If a file has none, its file date is used instead, which changes when files are copied or synced; the report says how many files that applies to.
- **Review queue.** Every possible sighting the model wasn't sure about, in one place. Two kinds always land here rather than counting straight away, whatever the confidence: **"one frame only"** (seen in a single frame below 70%) and **"too close to the lens"** (a big, smeared box, such as a hand or face while the camera is being set up). Your Yes and No answers are saved as images in **Training examples** (confirmed / false alarms), ready to upload to Roboflow for the next model.
- **Settings:**
  - models (add or swap);
  - the optional other-species model;
  - **camera locations** (name, latitude, longitude), used by the ArcGIS export. See below.

### Camera locations and ArcGIS

1. **Organise the footage by camera.** Ideally put one subfolder per camera inside a parent folder:
   `Camera traps\CAM01\...`, `Camera traps\CAM02\...`. Scan the parent folder. With **Each subfolder is a different camera** on (the default), each file is labelled with its subfolder's name. A single-camera folder works too; its camera name is the folder name unless you type another.
2. **Add the coordinates once, in Settings → Camera locations.** Use the same names, with latitude and longitude in decimal degrees (WGS84). In Google Maps, right-click the camera's spot and click the numbers to copy them. Pasting `50.6891, -1.9662` into the latitude box fills both boxes. Any camera that appears in your scans without a location is listed there, ready to fill in.
3. **Export.** On the Results page:
   - **Export for ArcGIS (CSV)** or **GeoJSON** gives that scan;
   - **All scans in one file** (next to the scan list) gives every scan together, with a `scan` column for when each was run.

   Every row gets its camera's coordinates. Coordinates are looked up when you export, so you can add or fix them later and just export again, with no rescanning. Results warns you if a camera has no location yet.
4. **Get it into ArcGIS Online:**
   - **CSV:** Content → New item → your CSV, then choose to locate the features by **latitude/longitude**.
   - **GeoJSON:** add it directly as a layer.

   Each row is one sighting: file, camera, date and time, result, animal, count, confidence, whether you confirmed it, and when it appeared in the video. Empty files get a row too, so you can map effort as well as sightings.

### Other animals and people (MegaDetector, optional)

Microsoft publishes **MegaDetector v6** ready to use. Download **MDV6-yolov10-c.zip** (about 8 MB, the compact version made for laptops) from the Sparrow Engine model zoo on Zenodo: https://zenodo.org/records/20864372 (or a newer version of that record). Don't unzip it.

- **To ship it with the app:** put the zip in the `models` folder before running `build_app_exe.bat`. Everyone who installs the app gets it, with nothing to add.
- **Or on one computer only:** Settings → Other animals and people → Add MegaDetector, and pick the zip.

Then the scan option **Also find other animals and people** reports other wildlife, and **Blur people** can blur anyone in saved images and clips. Scans with it switched on are slower, as each frame goes through two models.

---

## 5. If something goes wrong

| Problem | What to do |
|---|---|
| Build stops at "Installing packages failed" | Check the internet connection, then run `build_app_exe.bat` again. |
| App window is blank | Install Microsoft Edge WebView2 Runtime (free, from Microsoft); the app also works in the browser fallback. |
| A video plays as a slideshow | The browser can't play that format (common with AVI). The app then shows frames one by one; the boxes are still right. |
| "Couldn't open" on a file | The file is damaged or not a real video. It's listed so you can check it. |
| Scans are slow | Use Quick check for sorting, or build with `onnxruntime-directml` on a PC with a graphics card. |
| No model | Settings → Add a model…, and pick the `.onnx` file. |

For a developer: `python -m app.server` runs the desktop version at http://127.0.0.1:8765, and `python -m app.server --web` runs the online version.
