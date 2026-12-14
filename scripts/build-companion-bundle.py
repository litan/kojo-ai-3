#!/usr/bin/env python3
"""Build a self-contained, reproducible ai-companion bundle directory (and optional zip).

Public datasets are pinned by URL, SHA-256, and exact file selection in
scripts/companion-manifest.json and cached locally under --cache-dir so
rebuilds work offline and stay immune to upstream link rot.
"""
import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REQUIRED_MODELS = (
    'yolov8n',
    'face_detection_model',
    'face_feature_model',
    'mnist.djl.model',
    'mnist_data',
    'resnet18_embedding',
    'nst_model_pt',
)

STYLE_SAMPLE_SCENES = (
    'chicago_cropped.jpg',
    'golden_gate_bridge.png',
    'sailboat_cropped.jpg',
    'cornell_cropped.jpg',
    'stockholm_cropped.jpg',
    'turtle.png',
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def ensure_archive(name: str, spec: dict, cache_dir: Path, offline: bool) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / spec['filename']
    expected = spec['sha256'].lower()

    if target.is_file():
        actual = sha256_file(target)
        if actual != expected:
            raise SystemExit(
                f'Checksum mismatch for cached archive {target} ({name}):\n'
                f'  expected: {expected}\n'
                f'  actual:   {actual}'
            )
        return target

    if offline:
        raise SystemExit(
            f'Missing cached archive for {name} in --offline mode: {target}\n'
            f'Download {spec["url"]} into {cache_dir} or rerun without --offline.'
        )

    part = cache_dir / (spec['filename'] + '.part')
    print(f'Downloading {name}: {spec["url"]}')
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(spec['url']) as resp, part.open('wb') as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
    except Exception:
        if part.exists():
            part.unlink()
        raise

    actual = digest.hexdigest()
    if actual != expected:
        part.unlink()
        raise SystemExit(
            f'Checksum mismatch after downloading {spec["url"]} ({name}):\n'
            f'  expected: {expected}\n'
            f'  actual:   {actual}'
        )
    part.replace(target)
    return target


def write_image_bytes(raw: bytes, dest: Path, fmt: str, quality: int, bg_rgb: Tuple[int, int, int]) -> None:
    if fmt == 'raw':
        dest.write_bytes(raw)
        return
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit('Pillow (PIL) is required to convert manifest images. Install python3-pil / pillow.') from exc

    img = Image.open(io.BytesIO(raw))
    if fmt == 'jpeg':
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            rgba = img.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, bg_rgb + (255,))
            bg.paste(rgba, (0, 0), rgba)
            rgb = bg.convert('RGB')
        else:
            rgb = img.convert('RGB')
        rgb.save(dest, 'JPEG', quality=quality)
    elif fmt == 'png':
        img.save(dest, 'PNG')
    else:
        raise SystemExit(f'Unsupported image format in manifest: {fmt}')


def clear_files(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.is_file():
            child.unlink()


def materialize_photo_sets(
    manifest: dict,
    out_dir: Path,
    cache_dir: Path,
    offline: bool,
) -> Tuple[List[str], set]:
    archives_spec = manifest.get('archives', {})
    photo_sets = manifest.get('photo_sets', [])
    archive_paths: Dict[str, Path] = {}
    attribution_lines = [
        '# AI Companion Public Dataset Attribution',
        '',
        'This bundle was generated deterministically from `scripts/companion-manifest.json`.',
        '',
    ]
    populated_dests = set()

    for ps in photo_sets:
        arch_key = ps['archive']
        if arch_key not in archive_paths:
            archive_paths[arch_key] = ensure_archive(arch_key, archives_spec[arch_key], cache_dir, offline)
        arch_spec = archives_spec[arch_key]
        fmt = ps.get('format', 'jpeg').lower()
        ext = '.jpg' if fmt == 'jpeg' else ('.png' if fmt == 'png' else '')
        quality = int(ps.get('jpeg_quality', 92))
        bg = tuple(ps.get('background_rgb', [255, 255, 255]))
        dest_rel = ps['dest']
        populated_dests.add(dest_rel)

        attribution_lines.extend([
            f'## {ps["lab"]} — `{dest_rel}/`',
            '',
            f'- **Dataset:** {arch_spec["dataset"]}',
            f'- **Author:** {arch_spec["author"]}',
            f'- **License:** {arch_spec["license"]} ({arch_spec["license_url"]})',
            f'- **Source URL:** {arch_spec["url"]}',
            f'- **Archive SHA-256:** `{arch_spec["sha256"]}`',
        ])
        if ps.get('notes'):
            attribution_lines.append(f'- **Notes:** {ps["notes"]}')
        attribution_lines.append('')

        with zipfile.ZipFile(archive_paths[arch_key]) as zf:
            if 'classes' in ps:
                for cls_name, entries in ps['classes'].items():
                    cls_dir = out_dir / dest_rel / cls_name
                    clear_files(cls_dir)
                    attribution_lines.append(f'### `{dest_rel}/{cls_name}/`')
                    for idx, entry in enumerate(entries, 1):
                        filename = f'{idx:02d}{ext}' if ext else Path(entry).name
                        write_image_bytes(zf.read(entry), cls_dir / filename, fmt, quality, bg)
                        attribution_lines.append(f'- `{filename}` <- `{entry}`')
                    attribution_lines.append('')
                    print(f'Staged {len(entries)} images -> {cls_dir}')
            elif 'files' in ps:
                dest_dir = out_dir / dest_rel
                clear_files(dest_dir)
                for item in ps['files']:
                    if isinstance(item, dict):
                        entry = item['src']
                        filename = item['dst']
                    else:
                        entry = item
                        filename = Path(entry).name
                    write_image_bytes(zf.read(entry), dest_dir / filename, fmt, quality, bg)
                    attribution_lines.append(f'- `{filename}` <- `{entry}`')
                attribution_lines.append('')
                print(f'Staged {len(ps["files"])} images -> {dest_dir}')
            else:
                raise SystemExit(f'Photo set {ps["id"]} must define either "classes" or "files"')

    return attribution_lines, populated_dests


def copy_item(src: Path, dst: Path) -> None:
    if not src.exists():
        raise SystemExit(f'Missing local asset: {src}')
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def copy_mnist(src_dir: Path, dst_dir: Path, compress_gz: bool) -> None:
    if not src_dir.is_dir():
        raise SystemExit(f'Missing MNIST directory: {src_dir}')
    if src_dir.resolve() == dst_dir.resolve() and not compress_gz:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        if compress_gz and not item.name.endswith('.gz'):
            out_gz = dst_dir / (item.name + '.gz')
            with item.open('rb') as src_f, gzip.GzipFile(filename=item.name, mode='wb', fileobj=out_gz.open('wb'), mtime=0) as gz_f:
                shutil.copyfileobj(src_f, gz_f)
        else:
            copy_item(item, dst_dir / item.name)


def stage_models(
    root: Path,
    out_dir: Path,
    models_dir: Optional[Path],
    reference_root: Optional[Path],
    djl_cache: Optional[Path],
    gzip_mnist: bool,
) -> bool:
    sources: Optional[Dict[str, Path]] = None

    if models_dir is not None:
        sources = {name: models_dir / name for name in REQUIRED_MODELS}
    elif reference_root is not None or djl_cache is not None:
        if reference_root is None or djl_cache is None:
            raise SystemExit('Provide both --reference-root and --djl-cache (or use --models-dir).')
        sources = {
            'yolov8n': reference_root / 'object-detection/yolov8n',
            'face_detection_model': reference_root / 'face-id/face_detection_model',
            'face_feature_model': reference_root / 'face-id/face_feature_model',
            'mnist.djl.model': reference_root / 'netlib/classification/mnist.djl.model',
            'mnist_data': djl_cache / 'repo/dataset/cv/ai/djl/basicdataset/mnist/1.0',
            'resnet18_embedding': djl_cache / 'repo/model/cv/image_classification/ai/djl/pytorch/resnet18_embedding/0.0.1/resnet18_embedding',
            'nst_model_pt': root / 'examples/style-transfer-art/nst_model_pt',
        }
    else:
        default_models = root / 'examples/ai-companion/models'
        if all((default_models / name).exists() for name in REQUIRED_MODELS):
            sources = {name: default_models / name for name in REQUIRED_MODELS}

    if sources is None:
        return False

    for name, src in sources.items():
        dst = out_dir / 'models' / name
        if name == 'mnist_data':
            copy_mnist(src, dst, compress_gz=gzip_mnist)
        else:
            copy_item(src, dst)
    print(f'Staged {len(sources)} pretrained models -> {out_dir / "models"}')
    return True


def create_zip(bundle_dir: Path, zip_path: Path, prefix: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = prefix.strip('/')
    files = sorted(p for p in bundle_dir.rglob('*') if p.is_file())
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            rel = path.relative_to(bundle_dir).as_posix()
            arcname = f'{prefix}/{rel}' if prefix else rel
            zf.write(path, arcname)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f'Created zip archive ({len(files)} files, {size_mb:.1f} MB) -> {zip_path}')


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    companion_src = root / 'examples/ai-companion'
    default_manifest = root / 'scripts/companion-manifest.json'
    default_cache = Path.home() / '.cache/kojo-ai-companion'

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Target ai-companion bundle directory')
    parser.add_argument('--manifest', type=Path, default=default_manifest, help='Dataset manifest JSON')
    parser.add_argument('--cache-dir', type=Path, default=default_cache, help='Local cache for upstream archives')
    parser.add_argument('--offline', action='store_true', help='Never download; require archives in --cache-dir')
    parser.add_argument('--clean', action='store_true', help='Delete --out before building (blocked for repo dirs)')
    parser.add_argument('--only-photos', action='store_true', help='Only materialize manifest photos and attribution')
    parser.add_argument('--skip-models', action='store_true', help='Skip copying pretrained models into --out')
    parser.add_argument('--models-dir', type=Path, help='Directory containing the 7 staged pretrained models')
    parser.add_argument('--reference-root', type=Path, help='ai_fundamentals checkout (used with --djl-cache)')
    parser.add_argument('--djl-cache', type=Path, help='DJL cache directory, usually ~/.djl.ai/cache')
    parser.add_argument('--booklet-root', type=Path, help='ai-companion booklet dir (for my_rangoli.png)')
    parser.add_argument('--rangoli', type=Path, help='Explicit path to my_rangoli.png')
    parser.add_argument('--gzip-mnist', action='store_true', help='Store MNIST IDX files as .gz to save ~40 MB')
    parser.add_argument('--zip', dest='zip_path', type=Path, help='Optional output .zip archive path')
    parser.add_argument('--zip-prefix', default='ai-companion', help='Top-level directory inside --zip')
    args = parser.parse_args()

    out_dir = args.out.resolve()
    protected = {root.resolve(), (root / 'examples').resolve(), companion_src.resolve()}
    if args.clean:
        if out_dir in protected or out_dir in root.resolve().parents:
            raise SystemExit(f'Refusing to --clean protected directory: {out_dir}')
        if out_dir.exists():
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))

    if not args.only_photos and out_dir != companion_src.resolve():
        for lab in sorted(companion_src.glob('lab-*.kojo')):
            copy_item(lab, out_dir / lab.name)
        copy_item(companion_src / 'README.md', out_dir / 'README.md')
        for csv in sorted((companion_src / 'data').glob('*.csv')):
            copy_item(csv, out_dir / 'data' / csv.name)
        print(f'Copied lab scripts and CSVs -> {out_dir}')

    attribution_lines, populated_dests = materialize_photo_sets(
        manifest=manifest,
        out_dir=out_dir,
        cache_dir=args.cache_dir.expanduser().resolve(),
        offline=args.offline,
    )

    if not args.only_photos:
        copy_item(root / 'examples/style-transfer-art/style', out_dir / 'styles')
        copy_item(root / 'examples/style-transfer-art/style/sketch_cropped.png', out_dir / 'styles/sketch.png')

        if 'photos/street_classroom' not in populated_dests:
            for name in STYLE_SAMPLE_SCENES:
                copy_item(root / 'examples/style-transfer-art/content' / name, out_dir / 'photos/street_classroom' / name)

        rangoli_candidates = [
            args.rangoli,
            (args.booklet_root.parent / 'grade6-core/build/images/shape-20-print.png') if args.booklet_root else None,
            companion_src / 'photos/my_rangoli.png',
        ]
        for candidate in rangoli_candidates:
            if candidate is not None and candidate.is_file():
                copy_item(candidate, out_dir / 'photos/my_rangoli.png')
                break

        if not args.skip_models:
            staged = stage_models(
                root=root,
                out_dir=out_dir,
                models_dir=args.models_dir.expanduser().resolve() if args.models_dir else None,
                reference_root=args.reference_root.expanduser().resolve() if args.reference_root else None,
                djl_cache=args.djl_cache.expanduser().resolve() if args.djl_cache else None,
                gzip_mnist=args.gzip_mnist,
            )
            if not staged:
                print('Note: pretrained models were not found; pass --models-dir or --reference-root + --djl-cache to include them.')

    attr_path = out_dir / ('photos/ATTRIBUTION.md' if args.only_photos else 'ATTRIBUTION.md')
    attr_path.parent.mkdir(parents=True, exist_ok=True)
    attr_path.write_text('\n'.join(attribution_lines) + '\n', encoding='utf-8')
    print(f'Wrote {attr_path}')

    if args.zip_path:
        create_zip(out_dir, args.zip_path.resolve(), args.zip_prefix)

    print(f'Bundle ready at {out_dir}')


if __name__ == '__main__':
    main()
