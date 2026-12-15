"""Opt-in, node-local cache for immutable packed_v1 archives (Linux)."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
import warnings
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path


class SceneTarCache:
    """Share complete archives across local DataLoader workers.

    Writers hold the object lock through download and publication. The budget
    lock only protects reservations and eviction. Never block on an object
    lock while holding the budget lock.
    """

    def __init__(self, root, max_bytes=96 << 30, reserve_bytes=20 << 30):
        if not root or max_bytes <= 0 or reserve_bytes < 0:
            raise ValueError('Invalid TAR cache directory or capacity')
        self.root = Path(root) / 'v4t-tar-v1'
        self.max_bytes = max_bytes
        self.reserve_bytes = reserve_bytes
        self.stats = Counter()
        self._reported = Counter()

    @contextmanager
    def _lock(self, key, blocking=True):
        with (self.root / (key + '.lock')).open('ab') as lock:
            start = time.monotonic()
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            fcntl.flock(lock, flags)
            self.stats['lock_ms'] += int((time.monotonic() - start) * 1000)
            yield

    def _reclaim(self, size):
        used, candidates = 0, []
        for entry in os.scandir(self.root):
            if not re.fullmatch(r'[0-9a-f]{64}\.(tar|part)', entry.name):
                continue
            if entry.name.endswith('.part'):
                try:
                    with self._lock(entry.name[:64], blocking=False):
                        os.unlink(entry.path)  # abandoned writer
                    continue
                except BlockingIOError:
                    pass
            info = entry.stat()
            used += info.st_size
            if entry.name.endswith('.tar'):
                candidates.append((info.st_mtime_ns, entry.name, info.st_size))

        free = shutil.disk_usage(self.root).free
        required = max(used + size - self.max_bytes, self.reserve_bytes + size - free)
        if required <= 0:
            return used
        if required > sum(c[2] for c in candidates):
            raise OSError('Insufficient reclaimable space for TAR cache')
        target = max(required, used - int(self.max_bytes * 0.9))
        for _, name, length in sorted(candidates):
            try:
                with self._lock(name[:64], blocking=False):
                    (self.root / name).unlink()
            except BlockingIOError:
                continue
            self.stats['evictions'] += 1
            used -= length
            target -= length
            if target <= 0:
                break
        if (used + size > self.max_bytes
                or shutil.disk_usage(self.root).free < self.reserve_bytes + size):
            raise OSError('Insufficient space for TAR cache')
        return used

    def _reserve(self, part, size):
        # The usage hint counts reserved parts too. Invalidate it before
        # allocating so a killed writer can only cause an overestimate.
        with self._lock('budget'):
            hint = self.root / 'used'
            used = None
            if hint.exists() and not part.exists():
                with suppress(ValueError):
                    used = int(hint.read_text())
            hint.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
            if (used is None or used < 0 or used + size > self.max_bytes
                    or shutil.disk_usage(self.root).free < self.reserve_bytes + size):
                used = self._reclaim(size)
            with part.open('xb') as f:
                os.posix_fallocate(f.fileno(), 0, size)
            tmp = hint.with_suffix('.tmp')
            tmp.write_text(str(used + size))
            os.replace(tmp, hint)

    def _store(self, path, data):
        part = path.with_suffix('.part')
        try:
            self._reserve(part, len(data))
            with part.open('r+b') as f:
                f.write(data)
            with self._lock('budget'):
                os.replace(part, path)
        finally:
            if part.exists():
                with self._lock('budget'):
                    part.unlink(missing_ok=True)

    def _load(self, source, meta, extract):
        start = time.monotonic()
        data = source.read_bytes()
        self.stats['download_ms'] += int((time.monotonic() - start) * 1000)
        self.stats['obs_bytes'] += len(data)
        if (len(data) != meta['bytes']
                or hashlib.sha256(data).hexdigest() != meta['sha256']):
            raise ValueError(f'Invalid source TAR size or SHA-256: {source}')
        return data, extract(memoryview(data))

    def read(self, source, meta, extract):
        """Extract from a local file or the first download's memoryview."""
        key = meta.get('sha256', '')
        if not re.fullmatch('[0-9a-f]{64}', key):
            raise ValueError(f'Missing or invalid TAR SHA-256: {source}')
        path = self.root / (key + '.tar')
        self.stats['requests'] += 1
        downloading = False
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with self._lock(key):
                if path.exists():
                    start = time.monotonic()
                    try:
                        with path.open('rb', buffering=0) as f:
                            images = extract(f)
                    except (ValueError, KeyError, IndexError, TypeError, OverflowError):
                        self.stats['invalid'] += 1
                        with self._lock('budget'):
                            path.unlink(missing_ok=True)
                            (self.root / 'used').unlink(missing_ok=True)
                    else:
                        self.stats['hits'] += 1
                        self.stats['local_ms'] += int((time.monotonic() - start) * 1000)
                        self.stats['local_bytes'] += sum(map(len, images))
                        with suppress(OSError):
                            if time.time() - path.stat().st_mtime >= 60:
                                os.utime(path)
                        return images
                self.stats['misses'] += 1
                downloading = True
                data, images = self._load(source, meta, extract)
                downloading = False
                try:
                    if len(data) > self.max_bytes:
                        raise OSError('TAR exceeds cache capacity')
                    self._store(path, data)
                except OSError as exc:
                    self._fallback(exc)
                return images
        except OSError as exc:
            if downloading:
                raise  # Never hide a source read error.
            self._fallback(exc)
            return self._load(source, meta, extract)[1]
        finally:
            if self.stats['requests'] % 64 == 0:
                self._report()

    def _fallback(self, exc):
        self.stats['fallbacks'] += 1
        if self.stats['fallbacks'] == 1:
            warnings.warn(f'TAR cache unavailable, using source data: {exc}')

    def _report(self):
        # Merge deltas infrequently. Metrics must never block training on IO errors.
        try:
            with self._lock('stats'):
                path = self.root / 'stats.json'
                totals = Counter()
                with suppress(FileNotFoundError, ValueError):
                    totals.update(json.loads(path.read_text()))
                totals.update(self.stats - self._reported)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(totals))
                os.replace(tmp, path)
                self._reported = self.stats.copy()
                if totals['requests'] % 1024 == 0:
                    info = dict(totals, approx_cache_bytes=int((self.root / 'used').read_text()),
                                hit_rate=round(totals['hits'] / totals['requests'], 4))
                    print(f'[TAR cache] {json.dumps(info)}', flush=True)
        except (OSError, ValueError, TypeError):
            pass
