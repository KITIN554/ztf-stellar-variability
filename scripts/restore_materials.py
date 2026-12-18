#!/usr/bin/env python3
"""Restore the byte-exact notebook and its 254 inputs with Python's stdlib.

Run from the repository root with ``python3 scripts/restore_materials.py``.
No notebook code, model fitting, package installation, or network access occurs.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import zipfile

CHUNK_BYTES = 1024 * 1024
MANIFEST_RELATIVE = Path('archives/classification/manifest.json')


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def matches_file(path: Path, expected: dict) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected['bytes']
        and digest_file(path) == expected['sha256']
    )


def require_file(path: Path, expected: dict, description: str) -> None:
    if not matches_file(path, expected):
        raise ValueError(f'Проверка размера или SHA-256 не пройдена. {description}')


def safe_target(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if not relative or name.is_absolute() or '..' in name.parts or '\\' in relative:
        raise ValueError('Небезопасный относительный путь в манифесте или ZIP.')
    target = root.joinpath(*name.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Путь выходит за пределы целевой директории.')
    return target


def atomic_bytes(path: Path, data: bytes, expected: dict) -> bool:
    if matches_file(path, expected):
        return False
    if path.exists():
        raise FileExistsError(
            f'Существующий файл отличается от сохранённой версии. {path.name}'
        )
    if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
        raise ValueError('Контрольная сумма извлечённых данных не совпала.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.restore-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def restore_original(root: Path, manifest: dict) -> Path:
    archive_dir = root / MANIFEST_RELATIVE.parent
    parts = manifest['parts']
    if not parts or len({part['file'] for part in parts}) != len(parts):
        raise ValueError('Пустой список архивных частей или повторяющиеся имена.')
    for number, part in enumerate(parts, start=1):
        path = safe_target(archive_dir, part['file'])
        require_file(path, part, f'Архивная часть {number}')

    expected = manifest['original']
    original_dir = safe_target(root, expected['restore_directory'])
    original_path = safe_target(original_dir, expected['file'])
    if matches_file(original_path, expected):
        print('Исходный notebook уже восстановлен, SHA-256 совпадает.')
        return original_path
    if original_path.exists():
        raise FileExistsError('Существующий исходный notebook отличается от манифеста.')

    original_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_gzip = None
    temporary_original = None
    try:
        with tempfile.NamedTemporaryFile(dir=original_path.parent, prefix='.joined-', delete=False) as stream:
            temporary_gzip = Path(stream.name)
            for part in parts:
                with safe_target(archive_dir, part['file']).open('rb') as source:
                    shutil.copyfileobj(source, stream, CHUNK_BYTES)
        require_file(temporary_gzip, manifest['gzip'], 'Собранный gzip')

        restored_bytes = 0
        with tempfile.NamedTemporaryFile(dir=original_path.parent, prefix='.notebook-', delete=False) as stream:
            temporary_original = Path(stream.name)
            with gzip.open(temporary_gzip, 'rb') as source:
                for chunk in iter(lambda: source.read(CHUNK_BYTES), b''):
                    restored_bytes += len(chunk)
                    if restored_bytes > expected['bytes']:
                        raise ValueError('Распакованный notebook превышает заявленный размер.')
                    stream.write(chunk)
        require_file(temporary_original, expected, 'Восстановленный notebook')
        os.replace(temporary_original, original_path)
        temporary_original = None
        print('Исходный notebook восстановлен побайтно, SHA-256 совпадает.')
    finally:
        for temporary in (temporary_gzip, temporary_original):
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return original_path


def restore_inputs(root: Path, manifest: dict, original_path: Path) -> None:
    document = json.loads(original_path.read_bytes())
    bundle = document['metadata']['ztf_complete']
    raw = base64.b64decode(bundle['inputs_zip_base64'], validate=True)
    expected_zip = manifest['inputs_zip']
    if bundle['inputs_zip_sha256'] != expected_zip['sha256']:
        raise ValueError('SHA-256 входного ZIP расходится с манифестом оригинала.')
    if len(raw) != expected_zip['bytes'] or hashlib.sha256(raw).hexdigest() != expected_zip['sha256']:
        raise ValueError('Повреждён встроенный ZIP.')

    zip_path = safe_target(root, expected_zip['file'])
    atomic_bytes(zip_path, raw, expected_zip)
    del raw
    inputs_root = safe_target(root, 'data/inputs')
    inputs_root.mkdir(parents=True, exist_ok=True)
    expected_members = bundle['inputs']
    if len(expected_members) != expected_zip['member_count']:
        raise ValueError('Число входов расходится с манифестом упаковки.')

    restored = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)) or set(names) != set(expected_members):
            raise ValueError('Состав ZIP не соответствует встроенному манифесту.')
        if sum(member.file_size for member in members) != expected_zip['total_member_bytes']:
            raise ValueError('Суммарный размер входов расходится с манифестом.')
        for member in members:
            target = safe_target(inputs_root, member.filename)
            mode = (member.external_attr >> 16) & 0xFFFF
            if member.is_dir() or stat.S_ISLNK(mode):
                raise ValueError('Неожиданный тип элемента ZIP.')
            expected = expected_members[member.filename]
            if member.file_size != expected['bytes']:
                raise ValueError('Размер элемента ZIP расходится с манифестом.')
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != expected['sha256']:
                raise ValueError('SHA-256 элемента ZIP не совпал.')
            restored += atomic_bytes(target, data, expected)
    print(f'ZIP проверен. Входных файлов {len(expected_members)}, записано заново {restored}.')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root', type=Path, default=Path(__file__).resolve().parents[1],
        help='Корень репозитория. По умолчанию определяется по расположению скрипта.',
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest_path = root / MANIFEST_RELATIVE
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format_version') != 1:
        raise ValueError('Неизвестная версия манифеста упаковки.')
    original_path = restore_original(root, manifest)
    restore_inputs(root, manifest, original_path)
    print('Готово. Обучение и код notebook не запускались.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f'Восстановление остановлено. {error}', file=sys.stderr)
        raise SystemExit(1)
