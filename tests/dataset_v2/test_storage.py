import os

from dataset_v2.storage import _dev_is_rotational, is_rotational


def fake_sysfs(tmp_path):
    """sda (rotational) with partition sda1, nvme0n1 (not rotational), and a device with no queue/ info."""
    sys_root = tmp_path / 'sys'
    devices = sys_root / 'devices'
    for disk, rot in (('sda', '1'), ('nvme0n1', '0')):
        (devices / disk / 'queue').mkdir(parents=True)
        (devices / disk / 'queue' / 'rotational').write_text(rot + '\n')
    (devices / 'sda' / 'sda1').mkdir()
    (devices / 'odd').mkdir()
    (sys_root / 'dev' / 'block').mkdir(parents=True)
    (sys_root / 'class' / 'block').mkdir(parents=True)
    for name, path, mm in (('sda', 'sda', '8:0'), ('sda1', 'sda/sda1', '8:1'), ('nvme0n1', 'nvme0n1', '259:0'),
                           ('odd', 'odd', '7:0')):
        os.symlink(devices / path, sys_root / 'dev' / 'block' / mm)
        os.symlink(devices / path, sys_root / 'class' / 'block' / name)
    return str(sys_root)


def test_dev_is_rotational(tmp_path):
    sys_root = fake_sysfs(tmp_path)
    mi = str(tmp_path / 'none')
    assert _dev_is_rotational(os.makedev(8, 0), '/x', sys_root, mi) is True
    assert _dev_is_rotational(os.makedev(8, 1), '/x', sys_root, mi) is True       # partition: from its disk
    assert _dev_is_rotational(os.makedev(259, 0), '/x', sys_root, mi) is False
    assert _dev_is_rotational(os.makedev(7, 0), '/x', sys_root, mi) is None       # no queue/rotational
    assert _dev_is_rotational(os.makedev(9, 9), '/x', sys_root, mi) is None       # unknown device
    assert _dev_is_rotational(os.makedev(0, 50), '/x', sys_root, mi) is None      # anonymous, no mountinfo


def test_anonymous_dev_uses_mount_source(tmp_path):
    # btrfs and others report an anonymous device number (major 0); the mount's source device is used instead.
    sys_root = fake_sysfs(tmp_path)
    mi = tmp_path / 'mountinfo'
    mi.write_text(
        '1 0 0:30 / / rw - overlay overlay rw\n'
        '2 1 0:50 / /data rw shared:1 - btrfs /dev/nvme0n1 rw\n'
        '3 1 0:51 / /data/my\\040hdd rw - btrfs /dev/sda1 rw\n'
        '4 1 0:52 / /net rw - nfs host:/export rw\n'
    )
    dev = os.makedev(0, 51)
    assert _dev_is_rotational(dev, '/data/my hdd/set', sys_root, str(mi)) is True    # longest matching mount
    assert _dev_is_rotational(dev, '/data/my hdd', sys_root, str(mi)) is True
    assert _dev_is_rotational(dev, '/data/other', sys_root, str(mi)) is False
    assert _dev_is_rotational(dev, '/datax', sys_root, str(mi)) is None              # under /, source 'overlay'
    assert _dev_is_rotational(dev, '/net/a', sys_root, str(mi)) is None              # not a /dev source


def test_is_rotational_real_paths(tmp_path):
    assert is_rotational(str(tmp_path)) in (True, False, None)
    assert is_rotational(str(tmp_path / 'missing')) is None
