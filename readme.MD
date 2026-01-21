# Traffic Detector

A YOLOv11-based application for detecting traffic lights and signs in images, videos, and live streams. Supports both training custom models and running inference on various input sources.

## Features

- Detect traffic lights and signs in real-time
- Support for images, video files, directories, and webcam streams
- Train custom models by merging multiple YOLO-format datasets

## Installation

### Using pip
```bash
git clone https://github.com/Sams200/Traffic-Detector.git
cd Traffic-Detector
pip install -r requirements.txt
```

### Using conda
```bash
git clone https://github.com/Sams200/Traffic-Detector.git
cd Traffic-Detector
conda env create -f environment.yml
conda activate Traffic-Detector
```

## Quick Start

### Running Detection

Detect traffic lights in an image:
```bash
python traffic_detector.py detect --source path/to/image.jpg --show
```

Process a video and save results:
```bash
python traffic_detector.py detect --source path/to/video.mp4 --save
```

Run on webcam:
```bash
python traffic_detector.py detect --source 0 --show
```

### Training a Model

1. Prepare your datasets in YOLO format, organized into separate folders (e.g., `lights/` and `signs/`)

2. Create a configuration file `config.yaml`:
```yaml
LIGHTS_PATH: './lights'
SIGNS_PATH: './signs'
MERGED_PATH: './merged_dataset'
MODEL_SIZE: 'yolo11s.pt'
EPOCHS: 100
IMG_SIZE: 1280
BATCH_SIZE: 4
```

3. Run training:
```bash
python traffic_detector.py train --config config.yaml
```

The application will automatically merge your datasets and begin training.
If you run into memory limitations, try reducing `IMG_SIZE` or `BATCH_SIZE`

## Usage

### Detection
```bash
python traffic_detector.py detect [options]
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | (required) | Image path, directory, video path, or webcam index |
| `--model` | `-m` | `models/traffic_detector.pt` | Path to trained model weights |
| `--confidence` | `-c` | `0.5` | Confidence threshold for detections |
| `--iou` | | `0.45` | IoU threshold for non-maximum suppression |
| `--save` | | `false` | Save annotated results |
| `--save-dir` | | `results` | Directory to save results |
| `--show` | | `false` | Display results in a window |
| `--device` | | `auto` | Device to run on (auto, cpu, cuda, 0, etc.) |

### Training
```bash
python traffic_detector.py train --config path/to/config.yaml
```

#### Configuration Options

| Parameter | Description |
|-----------|-------------|
| `LIGHTS_PATH` | Path to traffic lights dataset (YOLO format) |
| `SIGNS_PATH` | Path to traffic signs dataset (YOLO format) |
| `MERGED_PATH` | Output path for merged dataset |
| `MODEL_SIZE` | Base YOLO model (e.g., `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`) |
| `EPOCHS` | Number of training epochs |
| `IMG_SIZE` | Input image size |
| `BATCH_SIZE` | Training batch size |

## Dataset Format

Datasets should follow the standard YOLO format:
```
dataset/
├── images/
│   ├── train/
│   ├── test/
│   └── val/
├── labels/
│   ├── train/
│   ├── test/
│   └── val/
└── data.yaml
```

## License

MIT