"""Install a captured image; no browser, network or external worker."""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import uuid

MAX_BYTES = 32 * 1024 * 1024


def install(root, source, expected, requested):
    if not isinstance(requested, str) or not requested or '\x00' in requested or '\\' in requested:
        raise ValueError('invalid output path')
    parts = requested.split('/')
    if any(p in ('', '.', '..', '.git') or p.startswith('.cgu-image-') for p in parts):
        raise ValueError('choose a normal workspace-relative path (no .git or ..)')
    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES:
            raise ValueError('saved asset is not a bounded regular file')
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('saved asset failed SHA-256 validation')
    suffix = Path(source).suffix.lower()
    allowed = {'.png': {'.png'}, '.jpg': {'.jpg', '.jpeg'}, '.webp': {'.webp'}}
    if suffix not in allowed or Path(parts[-1]).suffix.lower() not in allowed[suffix]:
        raise ValueError('output extension must match the captured image format')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        # Never follow symlinked destination ancestors. A missing directory can
        # be created as part of the user-authorized installation.
        for part in parts[:-1]:
            try:
                os.mkdir(part, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        tmp = '.cgu-image-' + uuid.uuid4().hex
        handle = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o644, dir_fd=fd)
        try:
            with os.fdopen(handle, 'wb') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            # Reopen the parent by path before publishing; refuse renames and
            # substitutions. Directory-fd link cannot overwrite an existing file.
            check = os.open(root, flags)
            try:
                for part in parts[:-1]:
                    child = os.open(part, flags, dir_fd=check)
                    os.close(check)
                    check = child
                a, b = os.fstat(fd), os.fstat(check)
                if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                    raise ValueError('destination parent changed during installation')
            finally:
                os.close(check)
            os.link(tmp, parts[-1], src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            os.fsync(fd)
        finally:
            os.unlink(tmp, dir_fd=fd)
    finally:
        os.close(fd)
    return {'path': requested, 'bytes': len(data), 'sha256': expected}


def main():
    try:
        print(json.dumps({'ok': True, **install(*sys.argv[1:])}, ensure_ascii=False))
    except (OSError, ValueError) as e:
        print(json.dumps({'ok': False, 'error': str(e)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
