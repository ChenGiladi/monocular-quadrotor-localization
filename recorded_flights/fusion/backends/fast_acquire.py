"""Fetch pinned, ungated model files from the publishers, checking SHA-256."""

import hashlib
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

MODELS = {
    "da3s": (
        "depth-anything/DA3-SMALL",
        "e08cab65ca0ec38e7826075418411ab90cab4da3",
        "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    ),
    "da3m": (
        "depth-anything/DA3METRIC-LARGE",
        "4010e39f3634a45bc60553321fb49fb760bd594e",
        "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776",
    ),
    "dpt": (
        "Intel/dpt-large",
        "bc15f29aa3a80d532f2ed650b5e16ac48d8958f9",
        "c173e7fd575c4d6c2164621063fed3a0e7e2eb6adbfb7c1845b364bc0fed9ce8",
    ),
    "da2": (
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "fd2c22027eaf20374204f14099b8341e1925ad39",
        "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
    ),
}
APPLE_CODE = "aa389cbb0b74341664ed663a0966c859905cd6c0"
WEIGHT_S = "depthpro2-s-bgcc6f8bg3.pt"
APPLE_SHA = "23ce46c7b39678e2e9d6983fbcfa2366e0f691ffedc300f6cb3efa082f2fc590"
APPLE_FILES = {
    "__init__.py": "ba4a7dd8d6fcfe3d32260f1d55d411fccce98ed5b2c713f924d75c83e56e981b",
    "cli.py": "17f95a3f21ed94379e51a121dbcd9b99416f62e2a7b1d321947b4c0a5bbf5751",
    "model.py": "0c97c9731679814a5c7150bf358ec41e33358339800152a9f6bff0a2786098cd",
    "network/__init__.py": "8ca8ed7f11eb9ee6d627843d7e4610d0d679c7ecccc6a0e426645e6040982eba",
    "network/decoder.py": "0fa27e03db7cdb8721a0131e0cebe1d6c6971af83b1f90c575a6fecd9bfc0dda",
    "network/encoder.py": "c4b467b484d12c988422d2e5d8e25bf445c8c332657735030fed16736c93a2b6",
    "network/fov.py": "fab6732b293403f7eadff32710bf14311dd957513042eaaac73b915d49d19dfb",
    "streaming.py": "f6feb102911221161fbf15576c983b7bc07449e9a3a620e3f7f4c32d602415c2",
    "utils.py": "eb459fd736e9e8a9287985b3d33ccca9e18d126ab2b5eb27c41d37a6dd1be19b",
}
DA3_CODE = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
BASE = Path(__file__).resolve().parents[1] / "internal/fast"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, dst, sha=None):
    if dst.exists():
        if sha and digest(dst) != sha:
            raise ValueError(f"Incorrect SHA256 for {dst.name}")
        return
    target = dst.with_suffix(dst.suffix + ".pending")
    print("Downloading", dst.name, flush=True)
    subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "4",
            "--connect-timeout",
            "20",
            "-o",
            str(target),
            url,
        ],
        check=True,
    )
    h = digest(target)
    if sha and h != sha:
        raise ValueError(f"Incorrect SHA256 for {dst.name}: {h}")
    target.replace(dst)
    print(dst.name, h, dst.stat().st_size, flush=True)


def download(key):
    repo, rev, sha = MODELS[key]
    here = BASE / key
    here.mkdir(exist_ok=True, parents=True)
    names = ["README.md", "config.json", "model.safetensors"]
    if key in ("dpt", "da2"):
        names.insert(1, "preprocessor_config.json")
    for name in names:
        fetch(
            f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
            here / name,
            sha if name == "model.safetensors" else None,
        )


def get_da3_source():
    BASE.mkdir(exist_ok=True, parents=True)
    archive = BASE / "da3-code.zip"
    fetch(
        f"https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/zip/{DA3_CODE}",
        archive,
        "a19b31f64ed11d5c38438ea0f3e0864eecc299044967026749304c3a03dcf053",
    )
    with ZipFile(archive) as z:
        if z.comment.decode() != DA3_CODE:
            raise ValueError("Wrong source revision")
        for filename in z.namelist():
            path = PurePosixPath(filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.parts[0] != f"Depth-Anything-3-{DA3_CODE}"
            ):
                raise ValueError(f"Invalid archive member {filename}")
            if "/src/depth_anything_3/" in filename or filename.endswith(
                ("/LICENSE", "/README.md", "/pyproject.toml")
            ):
                z.extract(filename, BASE)


def check_apple_source(root):
    for file, expected in APPLE_FILES.items():
        data = (root / file).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected Apple SDK file {file}")


def get_apple():
    """Fetch the research SDK and Small checkpoint from the official origins."""
    sdk = BASE / "dp2"
    sdk.mkdir(exist_ok=True, parents=True)
    origin = (
        f"https://raw.githubusercontent.com/apple-aiml-research/ml-depth-pro-2/{APPLE_CODE}"
    )
    for file in ["LICENSE", "LICENSE_MODEL", "ACKNOWLEDGEMENTS", "CITATION.cff", "README.md"]:
        fetch(f"{origin}/{file}", sdk / file)
    root = sdk / "src/depth_pro_2"
    for file, expected in APPLE_FILES.items():
        (root / file).parent.mkdir(exist_ok=True, parents=True)
        fetch(f"{origin}/src/depth_pro_2/{file}", root / file, expected)
    check_apple_source(root)
    fetch(
        f"https://ml-site.cdn-apple.com/models/depth-pro-2/{WEIGHT_S}",
        sdk / WEIGHT_S,
        APPLE_SHA,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "dp2":
            get_apple()
        elif name == "da3-source":
            get_da3_source()
        else:
            download(name)
