# Smart Parking Detection System

A local computer-vision application that detects free and occupied parking
spaces in a photo. The project uses a custom-trained YOLO11n segmentation model
and provides a simple Flask web interface for uploading or taking a photo,
running the analysis, viewing the detected masks, and downloading the result.

The application runs locally on the computer. It does not use Streamlit,
download another model, or start a training job. Photos stay on the computer
unless the optional Gemini verification step is turned on (see below).

## What the project does

The system accepts a parking-lot image and performs instance segmentation with
the included `STDbest.pt` model. Every detected parking space receives a class:

- Class `0`: free parking space
- Class `1`: occupied parking space

The result image uses semi-transparent masks:

- Green: free space
- Red: occupied space

The web page also reports:

- Free spaces
- Occupied spaces
- Total detected spaces

These values are counted directly from the model predictions. They are not
estimated from fixed values or entered manually.

## Main features

- Single-page local web interface
- Upload a JPG, PNG, or WebP image
- Take a photo with the browser camera
- File upload remains available if camera permission is denied
- Selected-image preview before analysis
- Analysis status and disabled submit button while processing
- Free, occupied, and total parking-space counters
- Green and red segmentation masks drawn from model polygons
- Downloadable PNG result
- Clear validation messages for missing, empty, unsupported, oversized, or
  unreadable files
- Model loaded once when the Flask process starts
- Model path resolved relative to `app.py`, independent of the terminal's
  current directory

## Gemini verification (optional)

YOLO is the main detector. Gemini (`gemini-3.5-flash-lite` by default) can be
turned on as a second step that checks YOLO's result:

1. YOLO scans the photo and finds parking spaces.
2. The photo is sent to Gemini, which marks every parked vehicle and every
   empty parking bay as boxes. Gemini does not see YOLO's result.
3. The app (not Gemini) merges the two:
   - a YOLO "free" space becomes "occupied" only if the centre of a vehicle
     Gemini found is inside it;
   - a YOLO "occupied" space becomes "free" only if Gemini found an empty bay
     there and no vehicle touches it;
   - vehicles and empty bays that match no YOLO space are added as boxes;
   - YOLO detections with confidence of 0.85 or more are never changed
     (`GEMINI_TRUST_YOLO_ABOVE`);
   - boxes too large to be a single vehicle or bay are ignored.

   A label therefore only changes when Gemini points at something visible in
   the photo.
5. The result image marks Gemini's changes: **yellow outline** = label fixed by
   Gemini, **blue outline** = missed space added by Gemini. The page also shows
   YOLO's own counts next to the final counts.

If the Gemini request fails (no key, wrong key, quota, network), the YOLO
result is still shown with the reason.

### Entering the API key

Get a key from Google AI Studio, then either:

- paste the key into the **Gemini API key** field on the page (under the
  photo picker). Pasting a key turns on **Verify with Gemini**; untick it to
  run YOLO only. Tick **Remember the key on this browser** to keep it
  in the browser's local storage; untick it to delete it; or
- set it on the computer before starting the app, so the field can stay empty:

  ```powershell
  $env:GEMINI_API_KEY = "your-key"
  .\.venv\Scripts\python.exe app.py
  ```

The key is sent only to this local Flask app, which uses it to call Google. It
is not saved on the server or written to logs. Never commit the key to Git.

Optional settings (environment variables):

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | none | Key used when the page field is empty |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `GEMINI_TRUST_YOLO_ABOVE` | `0.85` | YOLO confidence above which Gemini may not change a detection |

**Privacy:** with Gemini turned on, the photo is sent to Google's Gemini API.
Leave it off for photos that must not leave the computer.

## Model and inference settings

The included `STDbest.pt` file is the custom-trained YOLO11n-seg model used by
the application. It is loaded directly from the project root.

Inference settings are kept consistent with the project test notebook:

| Setting | Value |
| --- | ---: |
| Image size | `768` |
| Confidence threshold | `0.25` |
| Maximum detections | `300` |
| Free-space class | `0` |
| Occupied-space class | `1` |

The model is not reloaded for every request. One model instance is created when
the application starts and reused for subsequent analyses.

## Project structure

```text
smart-parking-detection--system/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── STDbest.pt
├── templates/
│   └── index.html
├── static/
│   ├── app.js
│   └── style.css
├── notebooks/
│   ├── 01_MetaPKLot_Dataset_Preparation.ipynb
│   ├── 02_MetaPKLot_YOLO11n_Seg_Training.ipynb
│   └── 03_MetaPKLot_Test_and_Photo_Demo.ipynb
└── outputs/
    ├── training/
    │   ├── results.csv
    │   └── results.png
    └── test/
        ├── test metrics and example images
        └── ultralytics_test/
            └── evaluation plots and prediction examples
```

Local-only files such as `.venv/`, generated datasets, Ultralytics `runs/`,
secrets, credentials, local databases, and user-uploaded demo photos are
excluded by `.gitignore`.

## File responsibilities

### Web application

- `app.py`: Flask entry point, model loading, upload validation, inference,
  mask drawing, counters, error responses, and local server configuration.
- `gemini_verifier.py`: optional Gemini step: builds the request, calls the
  Gemini API, and merges Gemini's vehicle and empty-bay boxes into the YOLO
  result.
- `tests/test_app.py`: automated tests (Gemini is replaced by a fake answer,
  so no key is needed).
- `templates/index.html`: single-page interface structure.
- `static/style.css`: responsive page styling.
- `static/app.js`: upload preview, camera access, photo capture, API request,
  result counters, error display, and result download.
- `STDbest.pt`: trained YOLO11n-seg model weights used at runtime.

### Notebooks

- `01_MetaPKLot_Dataset_Preparation.ipynb`: prepares the MetaPKLot data and
  creates YOLO segmentation labels and dataset splits.
- `02_MetaPKLot_YOLO11n_Seg_Training.ipynb`: trains and validates the
  YOLO11n-seg model.
- `03_MetaPKLot_Test_and_Photo_Demo.ipynb`: evaluates the trained model on the
  held-out test set and demonstrates photo inference and mask rendering.

The prepared experiment uses 4,200 training photos, 1,200 validation photos,
and 600 test photos from the MetaPKLot workflow recorded in the notebooks.
Google Colab imports inside the notebooks are intended for running those
notebooks in Colab; they are not required by the local Flask application.

### Saved outputs

- `outputs/training/results.csv`: training metrics by epoch.
- `outputs/training/results.png`: training and validation metric plots.
- `outputs/test/*.csv`: counting and segmentation test metrics.
- `outputs/test/*.png`: test summaries and example visualizations.
- `outputs/test/ultralytics_test/`: Ultralytics evaluation curves, confusion
  matrices, labels, and prediction examples.

The personal uploaded-photo demo is intentionally excluded from Git because it
may contain identifiable vehicles or license plates.

## Requirements

- Windows 10 or Windows 11
- Python 3.13
- A modern browser such as Chrome, Edge, or Firefox
- Sufficient memory for PyTorch and YOLO inference

The required Python packages are listed in `requirements.txt`:

- Flask
- Pillow
- Ultralytics
- Matplotlib
- Pandas
- PyYAML
- Shapely
- PyTorch

Streamlit is not used or installed by this project.

## Windows installation

Clone the repository and enter the project folder:

```powershell
git clone <repository-url>
cd smart-parking-detection--system
```

Create a virtual environment:

```powershell
py -3.13 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade `pip` and install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyTorch and Ultralytics are relatively large packages, so the first installation
can take several minutes.

## Starting the application

From the project folder, run:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the following address in a browser:

<http://127.0.0.1:5000>

The terminal should report that Flask is running on this address. Keep the
terminal open while using the site. Stop the server with `Ctrl+C`.

## Using the web interface

1. Select **Upload photo** to choose a local file, or select **Take photo** to
   request browser camera access.
2. Review the selected-photo preview.
3. Select **Analyze photo**.
4. Wait for the local model to finish processing the image.
5. Review the free, occupied, and total counts.
6. Inspect the green and red segmentation masks.
7. Select **Download result** to save the marked image as a PNG.

Camera access on `127.0.0.1` is handled by the browser. If permission is denied
or no camera is available, normal file upload continues to work.

## Upload validation

The backend validates both the filename extension and the real image format.

- Accepted formats: JPG/JPEG, PNG, and WebP
- Maximum request size: 20 MB
- Maximum resolution: 40 megapixels
- Phone photos stored sideways (EXIF rotation) are turned upright before
  analysis
- Empty uploads are rejected
- Unsupported extensions are rejected
- Files disguised with a different extension are rejected
- Corrupt or unreadable images are rejected

Uploaded images are processed in memory. The Flask application does not save
the original upload to an `uploads/` folder. It sends the photo to another
service only when Gemini verification is turned on.

## HTTP endpoints

### `GET /`

Returns the web interface.

### `GET /api/config`

Returns the Gemini model name and whether a server-side key is set.

### `POST /api/analyze`

Accepts a multipart form upload named `photo`. Optional form fields:
`use_gemini=1` and `gemini_api_key`.

Successful response:

```json
{
  "free": 6,
  "occupied": 5,
  "total": 11,
  "yolo": { "free": 5, "occupied": 5, "total": 10 },
  "gemini": { "used": true, "model": "gemini-3.5-flash-lite", "corrected": 1, "added": 1, "vehicles_seen": 6, "empty_bays_seen": 5 },
  "image": "data:image/png;base64,..."
}
```

If Gemini was requested but failed, `gemini.used` is `false` and
`gemini.error` explains why; the counts are YOLO's.

The `image` field contains the rendered result as a PNG data URL. Validation or
inference errors return JSON with an `error` message and an appropriate HTTP
status code.

## Running the tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests
```

The tests do not call Google; the Gemini answer is simulated.

## Privacy and Git safety

The repository is configured to exclude common sensitive and local files:

- Virtual environments and Python caches
- `.env` files
- Private keys and certificates
- Credential and secret JSON files
- Local databases
- IDE settings
- Temporary uploads
- Generated datasets and default Ultralytics run folders
- The personal uploaded-photo demo

The trained `STDbest.pt` model is intentionally included so other project
members can clone the repository and run the application without obtaining the
weights separately.

Before committing future changes, review them with:

```powershell
git status --short
git diff --check
```

Do not commit private parking photos, API keys, passwords, or credentials.

## Troubleshooting

### `STDbest.pt` was not found

Confirm that `STDbest.pt` exists in the same folder as `app.py`. The application
stops at startup if the model file is missing.

### `No module named ...`

Install all dependencies with the same Python interpreter used to start Flask:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PowerShell does not allow activation

Activation is optional. Run `.venv`'s Python directly using the commands shown
above.

### Camera permission was denied

Allow camera access in the browser settings, or continue with **Upload photo**.
The upload option does not depend on camera permission.

### Port 5000 is already in use

Stop the previous Flask process with `Ctrl+C`, then start the application again.
If the page shows an older design, restart Flask and refresh the browser with
`Ctrl+F5`.

### Analysis is slow

Inference time depends on the computer's processor, available memory, image
size, and PyTorch hardware support. The first prediction may be slower than
later predictions because the model and inference components are being
initialized.

## Current scope and limitations

- The system analyzes still images, not continuous video streams.
- Detection quality depends on camera angle, image clarity, lighting, parking
  layout, and similarity to the training data.
- The counters represent model predictions and may contain missed detections or
  incorrect classifications.
- The application uses the Flask development server and is intended for local
  project demonstrations, not public production hosting.
- The model recognizes the two classes used during training: free and occupied.
- The YOLO model was trained only on three fixed PKLot cameras. On other
  parking lots and camera angles it can miss most spaces; Gemini verification
  helps there, but Gemini's added spaces are boxes, not exact masks, and its
  answers can vary between runs.

## Technology stack

- Python
- Flask
- Ultralytics YOLO11n-seg
- PyTorch
- Pillow
- HTML
- CSS
- JavaScript
- Jupyter/Google Colab notebooks

## Project purpose

This project demonstrates an end-to-end computer-vision workflow: dataset
preparation, segmentation-model training, held-out evaluation, result
visualization, and deployment through a local web interface. It can be used as
an educational smart-parking prototype and as a foundation for future work such
as live camera streams, persistent statistics, multi-camera support, or a
production deployment.
