#!/usr/bin/env python3
"""Stage available local booklet assets. Never download or create an installer."""
from pathlib import Path
import argparse
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference-root', type=Path, required=True, help='ai_fundamentals checkout')
parser.add_argument('--djl-cache', type=Path, required=True, help='DJL cache directory, usually ~/.djl.ai/cache')
parser.add_argument('--booklet-root', type=Path, help='ai-companion source directory, for the Rangoli image')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
target = root / 'examples/ai-companion'

def copy(source, destination):
    if not source.exists():
        raise SystemExit(f'Missing local asset: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        shutil.copy2(source, destination)

for name, source in {
    'yolov8n': args.reference_root / 'object-detection/yolov8n',
    'face_detection_model': args.reference_root / 'face-id/face_detection_model',
    'face_feature_model': args.reference_root / 'face-id/face_feature_model',
    'mnist.djl.model': args.reference_root / 'netlib/classification/mnist.djl.model',
    'mnist_data': args.djl_cache / 'repo/dataset/cv/ai/djl/basicdataset/mnist/1.0',
    'resnet18_embedding': args.djl_cache / 'repo/model/cv/image_classification/ai/djl/pytorch/resnet18_embedding/0.0.1/resnet18_embedding',
    'nst_model_pt': root / 'examples/style-transfer-art/nst_model_pt',
}.items():
    copy(source, target / 'models' / name)
copy(root / 'examples/style-transfer-art/style', target / 'styles')
copy(root / 'examples/style-transfer-art/style/sketch_cropped.png', target / 'styles/sketch.png')
for label in ('fist', 'vee'):
    images = sorted((args.reference_root / 'webcam-image-classification/data' / label).glob('*.jpg'))
    if len(images) < 28:
        raise SystemExit(f'Need at least 28 source images for {label}')
    for split, files in [('train', images[:20]), ('test', images[20:28])]:
        for i, path in enumerate(files, 1):
            copy(path, target / f'photos/gestures_{split}' / label / f'{i:02}.jpg')
# Existing style-transfer sample photographs supply a small photo-mode smoke test.
for name in ('chicago_cropped.jpg', 'golden_gate_bridge.png', 'sailboat_cropped.jpg', 'cornell_cropped.jpg', 'stockholm_cropped.jpg', 'turtle.png'):
    copy(root / 'examples/style-transfer-art/content' / name, target / 'photos/street_classroom' / name)
if args.booklet_root:
    copy(args.booklet_root.parent / 'grade6-core/build/images/shape-20-print.png', target / 'photos/my_rangoli.png')
print(f'Staged local assets at {target}')
print('Face-pair photographs/manifest and waste photographs require a separately curated, labeled collection.')
