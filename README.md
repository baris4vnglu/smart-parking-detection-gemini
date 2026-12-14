# Smart Parking Detection System

A local computer-vision application that detects free and occupied parking
spaces in a photo. The project uses a custom-trained YOLO11n segmentation model
and provides a simple Flask web interface for uploading or taking a photo,
running the analysis, viewing the detected masks, and downloading the result.

The application runs locally on the computer. It does not use Streamlit, send
photos to an external API, download another model, or start a training job.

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
- Empty uploads are rejected
- Unsupported extensions are rejected
- Files disguised with a different extension are rejected
- Corrupt or unreadable images are rejected

Uploaded images are processed in memory. The Flask application does not save
the original upload to an `uploads/` folder or send it to another service.

## HTTP endpoints

### `GET /`

Returns the web interface.

### `POST /api/analyze`

Accepts a multipart form upload named `photo`.

Successful response:

```json
{
  "free": 5,
  "occupied": 5,
  "total": 10,
  "image": "data:image/png;base64,..."
}
```

The `image` field contains the rendered result as a PNG data URL. Validation or
inference errors return JSON with an `error` message and an appropriate HTTP
status code.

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
