import argparse
from typing import List, Dict, Union
import numpy as np
import cv2
from ultralytics import YOLO
import yaml
from pathlib import Path

class TrafficDetector:
    def __init__(
        self,
        model_path: str = 'models/traffic_detector.pt',
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'auto'
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.iou_threshold = iou_threshold

        self.model = YOLO(model_path)

        if device == 'auto':
            self.device = None
        else:
            self.device = device

        self.class_names = self.model.names
    
    def detect(
        self,
        source: Union[str, np.ndarray],
        save: bool = False,
        save_dir: str = 'results',
        show: bool = False,
        verbose: bool = True,
        track: bool = False
    ) -> List[Dict]:
        if track:
            results = self.model.track(
                source=source,
                conf=self.confidence,
                iou=self.iou_threshold,
                device=self.device,
                save=save,
                project=save_dir if save else None,
                show=False,
                verbose=verbose,
                persist=True,
                tracker="bytetrack.yaml"
            )
        else:
            results = self.model(
                source=source,
                conf=self.confidence,
                iou=self.iou_threshold,
                device=self.device,
                save=save,
                project=save_dir if save else None,
                show=False,
                verbose=verbose,
            )
        all_detections = []
        
        for result in results:
            frame_detections = {
                'image_path': result.path,
                'image_shape': result.orig_shape,
                'detections': []
            }
            
            if result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    detection = {
                        'class_id': int(boxes.cls[i]),
                        'class_name': self.class_names[int(boxes.cls[i])],
                        'confidence': float(boxes.conf[i]),
                        'bbox_xyxy': boxes.xyxy[i].tolist(),
                        'bbox_xywh': boxes.xywh[i].tolist(),
                    }
                    frame_detections['detections'].append(detection)
            
            all_detections.append(frame_detections)

            if show:
                annotated = result.plot()
                cv2.imshow('Detection', annotated)
                cv2.waitKey(0)
        cv2.destroyAllWindows()
        return all_detections
    
    def stream(
        self,
        source: Union[str, int] = 0,
        save: bool = False,
        save_dir: str = 'results'
    ):
        results = self.model.track(
            source=source,
            conf=self.confidence,
            iou=self.iou_threshold,
            device=self.device,
            stream=True,
            save=save,
            project=save_dir if save else None,
            show=True,
            persist=True,
            tracker="bytetrack.yaml"
        )

    def get_class_names(self) -> Dict[int, str]:
        return self.class_names
    
    def set_confidence(self, confidence: float):
        self.confidence = confidence
    
    def set_iou_threshold(self, iou: float):
        self.iou_threshold = iou

def detectCommand(args):
    # webcam source
    source = args.source
    if source.isdigit():
        source = int(source)

    # Initialize detector
    detector = TrafficDetector(
        model_path=args.model,
        confidence=args.confidence,
        iou_threshold=args.iou,
        device=args.device
    )

    if isinstance(source, int):
        # Webcam
        detector.stream(source=source, save=args.save, save_dir=args.save_dir)
    else:
        # Img, dir, or vid
        # Check if source is a video
        is_video = Path(source).suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']

        results = detector.detect(
            source=source,
            save=args.save,
            save_dir=args.save_dir,
            show=args.show,
            verbose=True,
            track=is_video
        )

        print("\n" + "=" * 60)
        print("DETECTION RESULTS")
        print("=" * 60)

        total_detections = 0
        for frame_result in results:
            print(f"\nImage: {frame_result['image_path']}")
            print(f"Shape: {frame_result['image_shape']}")
            print(f"Detections: {len(frame_result['detections'])}")

            for det in frame_result['detections']:
                print(f"  - {det['class_name']}: {det['confidence']:.2f}")
                total_detections += 1

        print(f"\nTotal detections: {total_detections}")
        if args.save:
            print(f"Results saved to: {args.save_dir}")

def trainModel(args):
    config_path = args.config
    # default config
    config = {
        'LIGHTS_PATH': './lights',
        'SIGNS_PATH': './signs',
        'MERGED_PATH': './merged_dataset',
        'MODEL_SIZE': 'yolo11s.pt',
        'EPOCHS': 100,
        'IMG_SIZE': 960,
        'BATCH_SIZE': 4,
    }
    # Load config
    try:
        with open(config_path, 'r') as f:
            file_config = yaml.safe_load(f)
        config.update(file_config)
        print(f"Configuration loaded from {config_path}")
    except FileNotFoundError:
        print(f"Error: Configuration file '{config_path}' not found")
        raise
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        raise

    from lib.train_traffic_detector import main as train_main
    train_main(config)


def main():
    parser = argparse.ArgumentParser(description='Traffic Detection Application')
    subparsers = parser.add_subparsers(dest='command')
    parser_detect = subparsers.add_parser(
        'detect',
        help='Detect traffic lights and signs in images, videos, and streams'
    )
    parser_detect.add_argument(
        '--model', '-m',
        type=str,
        default='models/traffic_detector.pt',
        help='Path to the trained model weights'
    )
    parser_detect.add_argument(
        '--source', '-s',
        type=str,
        required=True,
        help='Image path, directory, video path, or webcam index (0)'
    )
    parser_detect.add_argument(
        '--confidence', '-c',
        type=float,
        default=0.5,
        help='Confidence threshold (default: 0.5)'
    )
    parser_detect.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IoU threshold for NMS (default: 0.45)'
    )
    parser_detect.add_argument(
        '--save',
        action='store_true',
        help='Save annotated results'
    )
    parser_detect.add_argument(
        '--save-dir',
        type=str,
        default='results',
        help='Directory to save results (default: results)'
    )
    parser_detect.add_argument(
        '--show',
        action='store_true',
        help='Display results in a window'
    )
    parser_detect.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to run on (auto, cpu, cuda, 0, etc.)'
    )

    parser_train = subparsers.add_parser(
        'train',
        help='Train traffic detection model'
    )
    parser_train.add_argument(
        '--config', '-c',
        type=str,
        required=True,
        help='Config source path'
    )
    args = parser.parse_args()

    if args.command == 'detect':
        detectCommand(args)
    elif args.command == 'train':
        trainModel(args)
    elif args.command is None:
        parser.print_help()

if __name__ == '__main__':
    main()
