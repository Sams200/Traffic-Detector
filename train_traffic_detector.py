import os
import shutil
import random
import yaml
from pathlib import Path
from typing import Dict, List, Tuple
from ultralytics import YOLO

def load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: str):
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def get_class_names(yaml_path: str) -> List[str]:
    data = load_yaml(yaml_path)
    names = data.get('names', [])
    if isinstance(names, dict):
        return [names[i] for i in sorted(names.keys())]
    return names


def create_test_split(
    dataset_path: str,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[int, int]:
    random.seed(seed)
    
    train_images_dir = Path(dataset_path) / 'train' / 'images'
    train_labels_dir = Path(dataset_path) / 'train' / 'labels'
    test_images_dir = Path(dataset_path) / 'test' / 'images'
    test_labels_dir = Path(dataset_path) / 'test' / 'labels'
    
    test_images_dir.mkdir(parents=True, exist_ok=True)
    test_labels_dir.mkdir(parents=True, exist_ok=True)

    train_images = list(train_images_dir.glob('*.jpg')) + list(train_images_dir.glob('*.png'))
    total_images = len(train_images)

    num_test = int(total_images * test_ratio)
    test_images = random.sample(train_images, num_test)

    moved_count = 0
    for img_path in test_images:
        shutil.move(str(img_path), str(test_images_dir / img_path.name))

        label_name = img_path.stem + '.txt'
        label_path = train_labels_dir / label_name
        if label_path.exists():
            shutil.move(str(label_path), str(test_labels_dir / label_name))
        
        moved_count += 1

    return moved_count, total_images


def remap_labels(
    src_labels_dir: str,
    dst_labels_dir: str,
    class_offset: int
):
    src_path = Path(src_labels_dir)
    dst_path = Path(dst_labels_dir)
    dst_path.mkdir(parents=True, exist_ok=True)
    
    for label_file in src_path.glob('*.txt'):
        lines = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    old_class = int(parts[0])
                    new_class = old_class + class_offset
                    parts[0] = str(new_class)
                    lines.append(' '.join(parts))
        
        with open(dst_path / label_file.name, 'w') as f:
            f.write('\n'.join(lines))
            if lines:
                f.write('\n')

def copy_images(src_images_dir: str, dst_images_dir: str):
    src_path = Path(src_images_dir)
    dst_path = Path(dst_images_dir)
    dst_path.mkdir(parents=True, exist_ok=True)
    
    for img_file in src_path.glob('*'):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            shutil.copy2(str(img_file), str(dst_path / img_file.name))


def merge_datasets(
    lights_path: str,
    signs_path: str,
    output_path: str
) -> Dict:
    lights_classes = get_class_names(os.path.join(lights_path, 'data.yaml'))
    signs_classes = get_class_names(os.path.join(signs_path, 'data.yaml'))

    merged_classes = lights_classes + signs_classes
    signs_offset = len(lights_classes)

    for i, name in enumerate(merged_classes):
        source = "lights" if i < signs_offset else "signs"
        print(f"  {i}: {name} ({source})")

    output_dir = Path(output_path)
    for split in ['train', 'valid', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    stats = {'train': 0, 'valid': 0, 'test': 0}
    
    for split in ['train', 'valid', 'test']:
        print(f"\nProcessing {split} split...")

        lights_images = Path(lights_path) / split / 'images'
        lights_labels = Path(lights_path) / split / 'labels'
        
        if lights_images.exists():
            img_count = len(list(lights_images.glob('*')))
            copy_images(str(lights_images), str(output_dir / split / 'images'))
            for label_file in lights_labels.glob('*.txt'):
                shutil.copy2(str(label_file), str(output_dir / split / 'labels' / label_file.name))
            stats[split] += img_count

        signs_images = Path(signs_path) / split / 'images'
        signs_labels = Path(signs_path) / split / 'labels'
        
        if signs_images.exists():
            img_count = len(list(signs_images.glob('*')))
            copy_images(str(signs_images), str(output_dir / split / 'images'))
            remap_labels(str(signs_labels), str(output_dir / split / 'labels'), signs_offset)
            stats[split] += img_count

    merged_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(merged_classes),
        'names': merged_classes
    }
    
    yaml_path = output_dir / 'data.yaml'
    save_yaml(merged_yaml, str(yaml_path))
    
    print(f"\n{'='*60}")
    print("MERGE COMPLETE")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"Train images: {stats['train']}")
    print(f"Valid images: {stats['valid']}")
    print(f"Test images: {stats['test']}")
    print(f"Total classes: {len(merged_classes)}")
    
    return {
        'yaml_path': str(yaml_path),
        'classes': merged_classes,
        'stats': stats
    }


def train_model(
    data_yaml: str,
    model_name: str = 'yolo11n.pt',
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    project: str = 'runs/train',
    name: str = 'traffic_detector'
) -> str:

    print(f"Base model: {model_name}")
    print(f"Data config: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch size: {batch}")

    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=20,
        save=True,
        save_period=10,
        plots=True,
        verbose=True
    )

    best_weights = Path(project) / name / 'weights' / 'best.pt'
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Best model saved to: {best_weights}")
    
    return str(best_weights)


def validate_model(model_path: str, data_yaml: str):
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, split='test')
    
    print(f"\nTest Results:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    
    return metrics


def export_model(model_path: str, output_dir: str = 'models'):
    print("\n" + "="*60)
    print("EXPORTING MODEL")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    model = YOLO(model_path)

    final_model_path = output_path / 'traffic_detector.pt'
    shutil.copy2(model_path, str(final_model_path))
    print(f"PyTorch model saved to: {final_model_path}")
    
    return str(final_model_path)


def main(config=None):
    if config is None:
        config = {}

    LIGHTS_PATH = config.get('LIGHTS_PATH', './lights')
    SIGNS_PATH = config.get('SIGNS_PATH', './signs')
    MERGED_PATH = config.get('MERGED_PATH', './merged_dataset')
    MODEL_SIZE = config.get('MODEL_SIZE', 'yolo11s.pt')
    EPOCHS = config.get('EPOCHS', 100)
    IMG_SIZE = config.get('IMG_SIZE', 960)
    BATCH_SIZE = config.get('BATCH_SIZE', 4)
    
    print("="*60)
    print("TRAFFIC DETECTION MODEL TRAINING PIPELINE")
    print("="*60)
    print(f"Lights dataset: {LIGHTS_PATH}")
    print(f"Signs dataset: {SIGNS_PATH}")
    print(f"Output directory: {MERGED_PATH}")

    # Signs dataset didn't come with test split so I used this
    # To create that
    # print("\n" + "="*60)
    # print("CREATING TEST SPLIT FOR SIGNS DATASET")
    # print("="*60)
    # create_test_split(SIGNS_PATH, test_ratio=0.15, seed=42)
    # return 0

    # Merge the datasets into one big dataset
    print("\n" + "="*60)
    print("MERGING DATASETS")
    print("="*60)
    merge_info = merge_datasets(LIGHTS_PATH, SIGNS_PATH, MERGED_PATH)

    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    best_model_path = train_model(
        data_yaml=merge_info['yaml_path'],
        model_name=MODEL_SIZE,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE
    )

    print("\n" + "="*60)
    print("VALIDATING ON TEST SET")
    print("="*60)
    validate_model(best_model_path, merge_info['yaml_path'])

    print("\n" + "="*60)
    print("EXPORTING MODEL")
    print("="*60)
    final_model_path = export_model(best_model_path)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print(f"\nModel saved at: {final_model_path}")

if __name__ == '__main__':
    main()
