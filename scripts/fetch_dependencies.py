"""Downloads Embree 4.4.0 and Open Image Denoise 2.3.3 from their GitHub releases, checks the SHA-256 and unpacks them into ext/.

usage: python scripts/fetch_dependencies.py [linux|windows]     (default: this machine's system)

On Windows the DLLs are also copied to out/, beside render.exe. Nothing is installed system-wide.
"""

import hashlib, os, shutil, sys, tarfile, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, 'ext')
EMBREE = 'https://github.com/RenderKit/embree/releases/download/v4.4.0/'
OIDN = 'https://github.com/RenderKit/oidn/releases/download/v2.3.3/'
FILES = {
    'linux': [
        (
            'embree',
            EMBREE + 'embree-4.4.0.x86_64.linux.tar.gz',
            'cb3d4402537fc9165c76c3316b8953dcfea523cd1eaf588e2de7639864ee3c57',
        ),
        (
            'oidn',
            OIDN + 'oidn-2.3.3.x86_64.linux.tar.gz',
            '3c385230d9e6f63527ba72f2229594dbac5051674219d72e0044b5d0b841796f',
        ),
    ],
    'windows': [
        (
            'embree',
            EMBREE + 'embree-4.4.0.x64.windows.zip',
            'd951e5e6bd295c54cdd66be9cdb44a4e8c42fb38a99f94f79305e48765fc3454',
        ),
        (
            'oidn',
            OIDN + 'oidn-2.3.3.x64.windows.zip',
            '30e41f6fe648536ef5657b45bccd2b27c6caed6461c832bde4949b0f965be0e0',
        ),
    ],
}


def download(url, sha):
    path = os.path.join(EXT, url.rsplit('/', 1)[1])
    if not os.path.exists(path):
        print('downloading', url, flush=True)
        with urllib.request.urlopen(url) as r, open(path + '.part', 'wb') as f:
            shutil.copyfileobj(r, f)
        os.replace(path + '.part', path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != sha:
        sys.exit(f'{path}: checksum does not match, delete it and try again')
    return path


def unpack(archive, folder):
    if archive.endswith('.zip'):
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
    else:
        with tarfile.open(archive) as t:
            t.extractall(folder, filter='data')


def main():
    system = sys.argv[1] if len(sys.argv) > 1 else ('windows' if os.name == 'nt' else 'linux')
    if system not in FILES:
        sys.exit(__doc__)
    os.makedirs(EXT, exist_ok=True)
    for name, url, sha in FILES[system]:
        target = os.path.join(EXT, name)
        if os.path.exists(target):
            print(name, 'is already in ext/')
            continue
        archive = download(url, sha)
        tmp = target + '_unpacking'
        shutil.rmtree(tmp, ignore_errors=True)
        unpack(archive, tmp)
        inner = os.path.join(
            tmp, 'oidn-2.3.3.x86_64.linux'
        )  # build.sh expects ext/oidn/include; build.bat keeps the versioned folder
        if os.path.isdir(inner):
            os.replace(inner, target)
            os.rmdir(tmp)
        else:
            os.replace(tmp, target)
        print(name, 'unpacked to', target)
    if system == 'windows':
        out = os.path.join(ROOT, 'out')
        os.makedirs(out, exist_ok=True)
        for folder in ('embree/bin', 'oidn/oidn-2.3.3.x64.windows/bin'):
            folder = os.path.join(EXT, *folder.split('/'))
            for f in os.listdir(folder):
                # the CPU denoiser only: the renderer never asks for the CUDA, HIP and SYCL devices
                if f in (
                    'embree4.dll',
                    'tbb12.dll',
                    'OpenImageDenoise.dll',
                    'OpenImageDenoise_core.dll',
                    'OpenImageDenoise_device_cpu.dll',
                ):
                    shutil.copy2(os.path.join(folder, f), out)
        print('DLLs copied to', out)


if __name__ == '__main__':
    main()
