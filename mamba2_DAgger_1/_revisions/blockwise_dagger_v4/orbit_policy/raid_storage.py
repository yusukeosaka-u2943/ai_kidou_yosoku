"""Strict RAID admission and an explicit, tiny, exclusive write probe.

No import or read-only check creates files/directories, mounts storage, invokes
sudo, selects another destination, or touches an existing user's file.
"""
from pathlib import Path
import hashlib
import os
import re
import shutil
import uuid

DEFAULT_RAID_ROOT = Path('/mnt/raid5data/ai_kidou_yosoku')
DEFAULT_MOUNT = Path('/mnt/raid5data')


class RaidStorageError(OSError):
    pass


def _unescape(value):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), value)


def _mounts():
    records = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left, marker, right = line.partition(' - ')
        a, b = left.split(), right.split()
        if not marker or len(a) < 6 or len(b) < 3:
            raise RaidStorageError('cannot parse Linux mount information; no fallback destination')
        major, minor = map(int, a[2].split(':'))
        records.append(dict(mountpoint=Path(_unescape(a[4])).resolve(),
                            device=os.makedev(major, minor),
                            options=set(a[5].split(',')) | set(b[2].split(',')),
                            filesystem=b[0], source=_unescape(b[1])))
    return records


def _exclusive_probe(root, expected_device):
    """Create/read/remove only our new inode through a held directory descriptor."""
    name = '.orbit-write-probe-' + uuid.uuid4().hex
    payload = b'orbit-raid-write-probe-v1\n' + os.urandom(4096)
    expected_hash = hashlib.sha256(payload).hexdigest()
    rootfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    owned = None
    removed = False
    try:
        if os.fstat(rootfd).st_dev != expected_device:
            raise RaidStorageError('RAID device changed before write probe')
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=rootfd)
        st = os.fstat(fd); owned = (st.st_dev, st.st_ino)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=rootfd)
        with os.fdopen(fd, 'rb') as stream:
            actual_stat = os.fstat(stream.fileno())
            if (actual_stat.st_dev, actual_stat.st_ino) != owned:
                raise RaidStorageError('write probe inode changed; refusing to remove replacement')
            actual = stream.read()
        if len(actual) != len(payload) or hashlib.sha256(actual).hexdigest() != expected_hash:
            raise RaidStorageError('RAID write probe content hash mismatch')
        result = dict(performed=True, path=str(root/name), bytes=len(payload),
                      sha256=expected_hash, fsync=True, readback_verified=True)
    finally:
        try:
            if owned is not None:
                st = os.stat(name, dir_fd=rootfd, follow_symlinks=False)
                if (st.st_dev, st.st_ino) != owned:
                    raise RaidStorageError('probe pathname replaced; foreign file preserved')
                os.unlink(name, dir_fd=rootfd)
                os.fsync(rootfd)
                removed = True
        finally:
            os.close(rootfd)
    result['own_file_removed'] = removed
    return result


def validate_raid(destination=None, *, root=DEFAULT_RAID_ROOT,
                  expected_mount=DEFAULT_MOUNT, probe=False, required_free_bytes=0):
    """Read-only by default; missing/unmounted/RO storage always fails closed.

    Subdirectories of an existing dedicated root may be created only by later,
    explicit job code. This function does not create them. The expected mount
    must be the effective mount for both the root and requested destination.
    """
    root_input = Path(root).absolute()
    mount = Path(expected_mount).absolute()
    if root_input.resolve() != root_input or mount.resolve() != mount:
        raise RaidStorageError('RAID root/mount must not traverse symlinks')
    root = root_input.resolve(); mount = mount.resolve()
    if not root.is_dir():
        raise RaidStorageError(f'RAID dedicated root is missing or not a directory: {root}; no mkdir/fallback')
    if not root.is_relative_to(mount) or root == mount:
        raise RaidStorageError('dedicated root must be strictly below the expected RAID mount')
    destination = root if destination is None else Path(destination).absolute().resolve()
    if not destination.is_relative_to(root):
        raise RaidStorageError(f'destination escapes dedicated RAID root: {destination}')
    records = _mounts()
    expected = [row for row in records if row['mountpoint'] == mount]
    if len(expected) != 1:
        raise RaidStorageError(f'expected RAID mount is unavailable: {mount}; no ordinary-disk fallback')
    row = expected[0]
    for location in (root, destination):
        active = [item for item in records if location.is_relative_to(item['mountpoint'])]
        if not active or max(active, key=lambda item:len(item['mountpoint'].parts))['mountpoint'] != mount:
            raise RaidStorageError('destination is on an unexpected nested/different mount')
    if 'ro' in row['options'] or 'rw' not in row['options']:
        raise RaidStorageError(f'RAID mount is read-only: {mount}')
    if root.stat().st_dev != row['device'] or mount.stat().st_dev != row['device']:
        raise RaidStorageError('RAID device and mount record disagree')
    if not os.access(root, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError(f'RAID dedicated root is not readable/writable/searchable: {root}')
    existing = destination
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir():
        existing = existing.parent
    if not existing.is_relative_to(root) or existing.stat().st_dev != row['device']:
        raise RaidStorageError('existing destination parent is not on the validated RAID')
    if not os.access(existing, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError(f'destination parent lacks required access: {existing}')
    if isinstance(required_free_bytes, bool) or not isinstance(required_free_bytes, int) or required_free_bytes < 0:
        raise ValueError('required_free_bytes must be a nonnegative integer')
    free = shutil.disk_usage(root).free
    if free < required_free_bytes:
        raise RaidStorageError(f'RAID capacity insufficient: need {required_free_bytes} bytes, free {free} bytes')
    result = dict(root=str(root), destination=str(destination), expected_mount=str(mount),
                  mount_source=row['source'], filesystem=row['filesystem'], device=row['device'],
                  writable=True, free_bytes=free, required_free_bytes=required_free_bytes,
                  readonly_check=True, fallback_allowed=False,
                  probe=dict(performed=False))
    if probe:
        result['probe'] = _exclusive_probe(root, row['device'])
    return result
