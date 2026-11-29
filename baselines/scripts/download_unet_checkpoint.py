#!/usr/bin/env python3
"""Fetch one fixed author-published U-Net checkpoint from a remote ZIP by Range.

No model is executed. Never downloads the complete 12.7 GB ZIP. The selected
station/fold is fixed before target evaluation, not chosen using target labels.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib

URL = 'https://zenodo.org/api/records/18758987/files/weights.zip/content'
RECORD = 'https://zenodo.org/records/18758987'
ENTRY = 'weights_to_share/DiglisLock_fold1_best.pt'
TOTAL_BYTES = 12737097321
# Locally pinned from the CRC-verified author release downloaded during package validation.
PINNED_CHECKPOINT_SHA256 = '2c8e2d27c7eecf03f7425532865d6adde923dce355be1d7850165c5266fe252c'
EXPECTED = {'filename': ENTRY, 'compress_type': 8, 'compress_size': 638256531,
            'file_size': 701150647, 'header_offset': 79, 'CRC': 0x7a67e622}


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def open_range(url, start, end, total, timeout=40):
    if not 0 <= start <= end < total:
        raise ValueError('Invalid byte range')
    req = urllib.request.Request(url, headers={
        'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity',
        'User-Agent': 'E18-Published-Water-UNet/1.0'})
    response = urllib.request.urlopen(req, timeout=timeout)
    try:
        if response.status != 206:
            raise ValueError(f'Server ignored Range (status={response.status}); refusing full ZIP download')
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', '').strip())
        if not match or tuple(map(int, match.groups())) != (start, end, total):
            raise ValueError('Server Content-Range does not match the exact requested range and archive size')
        length = response.headers.get('Content-Length')
        if length is not None and int(length) != end - start + 1:
            raise ValueError('Incorrect ranged Content-Length')
        if response.headers.get('Content-Encoding', 'identity').lower() not in ('', 'identity'):
            raise ValueError('Unexpected content encoding for ZIP range')
        return response
    except Exception:
        response.close()
        raise


class RemoteRangeFile(io.RawIOBase):
    """Small metadata reads for Python's ZIP/ZIP64 central-directory parser."""
    def __init__(self, url, total, timeout=40):
        super().__init__()
        self.url, self.total, self.timeout, self.position = url, total, timeout, 0
        self.downloaded_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        value = offset if whence == 0 else self.position + offset if whence == 1 else self.total + offset if whence == 2 else None
        if value is None or value < 0:
            raise ValueError('Invalid ZIP seek')
        self.position = value
        return value

    def read(self, size=-1):
        size = self.total - self.position if size < 0 else min(size, self.total - self.position)
        if size <= 0:
            return b''
        if size > 2 * 1024 * 1024:
            raise ValueError('ZIP metadata read exceeded 2 MiB; refusing accidental full archive read')
        with open_range(self.url, self.position, self.position + size - 1, self.total, self.timeout) as response:
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError('Truncated or oversized ZIP metadata response')
        self.position += size
        self.downloaded_bytes += size
        return data


def inspect_entry(url=URL, total=TOTAL_BYTES, expected=EXPECTED, timeout=40):
    reader = RemoteRangeFile(url, total, timeout)
    with zipfile.ZipFile(reader) as archive:
        selected = [info for info in archive.infolist() if info.filename == expected['filename']]
        if len(selected) != 1:
            raise ValueError('Expected exactly one fixed checkpoint in the archive')
        info = selected[0]
        for field, value in expected.items():
            if getattr(info, field) != value:
                raise ValueError(f'Published ZIP entry metadata changed: {field}')
        if info.is_dir() or info.flag_bits & 1:
            raise ValueError('Checkpoint ZIP entry is a directory or encrypted')
        entry_path = PurePosixPath(info.filename)
        if entry_path.is_absolute() or '..' in entry_path.parts:
            raise ValueError('Unsafe ZIP member name')
        reader.seek(info.header_offset)
        raw_header = reader.read(30)
        values = struct.unpack('<IHHHHHIIIHH', raw_header)
        if values[0] != 0x04034b50:
            raise ValueError('Invalid ZIP local-header signature')
        local_flags, local_method, filename_length, extra_length = values[2], values[3], values[-2], values[-1]
        if local_flags & 1 or local_method != info.compress_type:
            raise ValueError('ZIP local compression/encryption does not match central directory')
        local_name = reader.read(filename_length).decode('utf-8' if local_flags & 0x800 else 'cp437')
        if local_name != info.filename:
            raise ValueError('ZIP local member filename differs from central directory')
        data_offset = info.header_offset + 30 + filename_length + extra_length
        if data_offset + info.compress_size > total:
            raise ValueError('ZIP member extends beyond archive')
        return {'record': RECORD, 'url': url, 'total_archive_bytes': total,
                **expected, 'data_offset': data_offset,
                'crc32_hex': f'{info.CRC:08x}',
                'metadata_bytes_downloaded': reader.downloaded_bytes,
                'selection_rule': 'Alphabetically first site, fold1; fixed before target inference',
                'whole_archive_downloaded': False}


def file_checks(path):
    digest, crc, count = hashlib.sha256(), 0, 0
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
            count += len(chunk)
    return {'bytes': count, 'sha256': digest.hexdigest(), 'crc32_hex': f'{crc & 0xffffffff:08x}'}


def verified_cache(output, expected=EXPECTED):
    output = Path(output)
    if not output.exists():
        return None
    if not output.is_file() or output.stat().st_size != expected['file_size']:
        raise ValueError(f'Existing checkpoint has unexpected size: {output}')
    checks = file_checks(output)
    if expected is EXPECTED and checks['sha256'] != PINNED_CHECKPOINT_SHA256:
        raise ValueError('Existing checkpoint differs from the pinned author release SHA256')
    if int(checks['crc32_hex'], 16) != expected['CRC']:
        raise ValueError('Existing checkpoint CRC32 mismatch; refusing to overwrite it automatically')
    receipt = output.with_suffix(output.suffix + '.provenance.json')
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding='utf-8'))
        if old.get('checkpoint', {}).get('sha256') != checks['sha256']:
            raise ValueError('Existing checkpoint SHA256 differs from its previous download receipt')
    return checks


def fetch_compressed(metadata, compressed_path, timeout=40, retries=4):
    compressed_path = Path(compressed_path)
    expected_size = metadata['compress_size']
    compressed_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = compressed_path.with_suffix(compressed_path.suffix + '.identity.json')
    identity = {k: metadata[k] for k in ('url', 'total_archive_bytes', 'filename', 'compress_type', 'compress_size', 'file_size', 'header_offset', 'CRC', 'data_offset')}
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding='utf-8')) != identity:
            raise ValueError('Partial-download identity differs from this immutable checkpoint')
    elif compressed_path.exists():
        raise ValueError('Partial file has no identity receipt; refusing unsafe resume')
    else:
        atomic_json(lock_path, identity)
    if compressed_path.exists() and compressed_path.stat().st_size > expected_size:
        raise ValueError('Partial compressed file exceeds expected entry size')
    for attempt in range(retries):
        completed = compressed_path.stat().st_size if compressed_path.exists() else 0
        if completed == expected_size:
            return
        start = metadata['data_offset'] + completed
        end = metadata['data_offset'] + expected_size - 1
        print(f'Checkpoint download: {completed}/{expected_size} compressed bytes; attempt {attempt + 1}', flush=True)
        try:
            with open_range(metadata['url'], start, end, metadata['total_archive_bytes'], timeout) as response, compressed_path.open('ab') as out:
                previous_report = completed
                while completed < expected_size:
                    chunk = response.read(min(2 * 1024 * 1024, expected_size - completed))
                    if not chunk:
                        raise EOFError('Interrupted ranged checkpoint download')
                    out.write(chunk)
                    completed += len(chunk)
                    if completed - previous_report >= 64 * 1024 * 1024 or completed == expected_size:
                        print(f'Checkpoint download: {completed}/{expected_size} compressed bytes', flush=True)
                        previous_report = completed
                out.flush()
                os.fsync(out.fileno())
            return
        except Exception as exc:
            if attempt + 1 == retries:
                raise RuntimeError(f'Checkpoint download incomplete; partial bytes retained for resume: {exc}') from exc
            print(f'Retrying the same checkpoint range: {exc}', file=sys.stderr, flush=True)
            time.sleep(min(attempt + 1, 3))


def decompress_checkpoint(compressed_path, output, metadata):
    output = Path(output)
    temp = output.with_name(output.name + '.verified.tmp')
    inflater = zlib.decompressobj(-15)
    digest, crc, size = hashlib.sha256(), 0, 0
    try:
        with Path(compressed_path).open('rb') as source, temp.open('wb') as dest:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                data = inflater.decompress(chunk)
                size += len(data)
                if size > metadata['file_size']:
                    raise ValueError('Expanded checkpoint exceeds the published size')
                digest.update(data)
                crc = zlib.crc32(data, crc)
                dest.write(data)
            data = inflater.flush()
            size += len(data)
            digest.update(data)
            crc = zlib.crc32(data, crc)
            dest.write(data)
            dest.flush()
            os.fsync(dest.fileno())
        if not inflater.eof or inflater.unused_data or size != metadata['file_size']:
            raise ValueError('Incomplete or invalid deflated checkpoint payload')
        if crc & 0xffffffff != metadata['CRC']:
            raise ValueError('Checkpoint CRC32 does not match the published ZIP central directory')
        checks = {'bytes': size, 'sha256': digest.hexdigest(), 'crc32_hex': f'{crc & 0xffffffff:08x}'}
        if checks['sha256'] != PINNED_CHECKPOINT_SHA256:
            raise ValueError('Downloaded checkpoint differs from pinned author release SHA256')
        os.replace(temp, output)
        return checks
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Local .pt file, normally weights/DiglisLock_fold1_best.pt')
    parser.add_argument('--metadata-only', action='store_true', help='Validate remote ZIP entry with small Range reads; download no model payload')
    parser.add_argument('--validate-only', action='store_true', help='Check an existing cached checkpoint only; no network')
    parser.add_argument('--timeout', type=int, default=40)
    args = parser.parse_args(argv)
    if args.metadata_only and args.validate_only:
        parser.error('Choose only one validation mode')
    output = args.output.expanduser().resolve()
    if args.validate_only or (output.exists() and not args.metadata_only):
        checks = verified_cache(output)
        if checks is None:
            raise FileNotFoundError(f'No downloaded checkpoint at {output}')
        print(json.dumps({'status': 'verified_cache', 'checkpoint': str(output), **checks}, ensure_ascii=False))
        return 0
    metadata = inspect_entry(timeout=args.timeout)
    if args.metadata_only:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    compressed = output.with_suffix(output.suffix + '.deflate.part')
    fetch_compressed(metadata, compressed, timeout=args.timeout)
    checks = decompress_checkpoint(compressed, output, metadata)
    provenance = {'status': 'downloaded_and_verified', 'source': metadata,
                  'checkpoint': checks, 'checkpoint_path': str(output),
                  'verification': 'ZIP member CRC32+size and pinned locally-verified author-release SHA256; whole archive MD5 not computed',
                  'training_performed': False, 'model_code_executed': False}
    atomic_json(output.with_suffix(output.suffix + '.provenance.json'), provenance)
    compressed.unlink(missing_ok=True)
    compressed.with_suffix(compressed.suffix + '.identity.json').unlink(missing_ok=True)
    print(json.dumps({'status': provenance['status'], 'checkpoint': str(output), **checks}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)
