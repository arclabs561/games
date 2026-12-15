"""Download the models and data this package uses, each pinned by SHA-256.

Nothing here is committed to the repository. Files go to codenames/.cache/.
Cached files are checked on every fetch. For archives, the pinned download is
kept as .source.zip or .source.tgz and checked before comparing its members.
An older extracted-only cache needs the source archive once to authenticate it.

    uv run python -m codenames.fetch all          # everything that can be fetched
    uv run python -m codenames.fetch potion eat   # some of it

Sources and licenses (see the README for how each was checked):

- wordnet: Princeton WordNet 3.0, as packaged by NLTK on GitHub. WordNet 3.0 license.
- potion: potion-base-8M (MinishLab, MIT), repacked to int8 by the npm package
  @jigyasudham/veto-model 1.0.1 (MIT).
- wordllama: the l2_supercat 256-dimension table shipped inside the wordllama 0.4.0.post1
  wheel on PyPI (MIT).
- granite: IBM granite-embedding-small-english-r2 (Apache-2.0), the 8-bit ONNX export by
  onnx-community, unchanged, in the npm package isorite-model-granite 1.0.0.
- bge: BAAI bge-small-en-v1.5 (MIT), int8 ONNX, in the npm package
  impro-plugin-semantic-mute-model 1.0.1 (MIT).
- cultural: the guessing task of the Cultural Codes dataset (Shaikh et al. 2023,
  github.com/SALT-NLP/codenames): human Codenames Duet guesses. The repository has no
  license file; the paper says the authors plan to release it under CC BY-SA 4.0.
- eat: the Edinburgh Associative Thesaurus as JSON (github.com/dariusk/ea-thesaurus), which
  states the data are under the UK Open Government Licence.

The Small World of Words norms (CC BY-NC-ND 3.0) and the USF norms (copyright of their
authors, no license given) cannot be fetched by a script: download them by hand from the
pages that `uv run python -m codenames.fetch swow usf` prints, into codenames/.cache/.
"""

import argparse
import hashlib
import io
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

CACHE = Path(__file__).parent / ".cache"


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    members: dict[str, str]  # path inside the archive -> file name under CACHE/<name>/
    kind: str  # "zip", "tgz", "file", or "files" (each member fetched from url + path)


SOURCES = {
    "wordnet": Source(
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
        "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
        {
            f"wordnet/{f}": f
            for f in (
                "LICENSE",
                "lexnames",
                "data.noun",
                "index.noun",
                "index.verb",
                "index.adj",
                "index.adv",
            )
        },
        "zip",
    ),
    "potion": Source(
        "https://registry.npmjs.org/@jigyasudham/veto-model/-/veto-model-1.0.1.tgz",
        "015fc9cb2b645a255393bfcbb862e081489358408ab4e6007d6114c791efd436",
        {
            "package/model/embeddings.int8.bin": "embeddings.int8.bin",
            "package/model/scales.f32.bin": "scales.f32.bin",
            "package/model/tokenizer.json": "tokenizer.json",
            "package/model/golden.json": "golden.json",
            "package/LICENSE.potion-base-8M": "LICENSE",
        },
        "tgz",
    ),
    "wordllama": Source(
        "https://files.pythonhosted.org/packages/f4/01/b7f3d70ad44c1c7d35914f0db93893882ce0f5e2cb7341215dc89a153cfa/"
        "wordllama-0.4.0.post1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "2dc004ed04438e4a9ce263ef69b1d7dcc5099da7277e08ddedfd35810428ba31",
        {
            "wordllama/weights/l2_supercat_256.safetensors": "l2_supercat_256.safetensors",
            "wordllama/tokenizers/l2_supercat_tokenizer_config.json": "tokenizer.json",
        },
        "zip",
    ),
    "granite": Source(
        "https://registry.npmjs.org/isorite-model-granite/-/isorite-model-granite-1.0.0.tgz",
        "8d8ab528ae289dfc81fd2bfa80c867ca0c8342a2d98f7c86141df4b15fdf028c",
        {
            "package/model.onnx": "model.onnx",
            "package/model_quantized.onnx_data": "model_quantized.onnx_data",
            "package/tokenizer.json": "tokenizer.json",
            "package/LICENSE": "LICENSE",
        },
        "tgz",
    ),
    "bge": Source(
        "https://registry.npmjs.org/impro-plugin-semantic-mute-model/-/impro-plugin-semantic-mute-model-1.0.1.tgz",
        "096deebc38e548cfbcd3fbf6992e2b9be8e4044ee27655bc34dc749387aeea6c",
        {
            "package/bge-small-en-v1.5-q8.onnx": "model.onnx",
            "package/bge-small-en-v1.5-tokenizer.json": "tokenizer.json",
        },
        "tgz",
    ),
    "cultural": Source(
        "https://raw.githubusercontent.com/SALT-NLP/codenames/9bf4550e681f7a42ac406439b00b0c717f59f13c/data/",
        "",
        {
            "generate_guess_task/train.csv": "guess_train.csv",
            "generate_guess_task/val.csv": "guess_val.csv",
            "generate_guess_task/test.csv": "guess_test.csv",
        },
        "files",
    ),
    "eat": Source(
        "https://raw.githubusercontent.com/dariusk/ea-thesaurus/36c4bb066ba270a2b207c1938b24be3b7348722b/ea-thesaurus.json",
        "ad1d948d0547724a7a3687c1d1fa6e681d903110dc5f8cccfb2825258f78653e",
        {"": "ea-thesaurus.json"},
        "file",
    ),
}

# Hashes of the files fetched one by one.
FILE_SHA256 = {
    "guess_train.csv": "a13768d8de0427100337d96a1ccf046b2e095f03a777d80d033a8cfcd900c70b",
    "guess_val.csv": "13572d274f615e2b0717b53eeb58a0817d9ec7acc4aa791f4d559e73810caf8e",
    "guess_test.csv": "dc2528641dcbab97e29ec22078bd3a8a74d39e83097cadc638a6ce4d87797d2e",
}

MANUAL = {
    "swow": "Small World of Words, SWOW-EN18 'strength' file, CC BY-NC-ND 3.0, from "
    "https://smallworldofwords.org/en/project/research . Save the file named "
    "strength.SWOW-EN.R123.*.csv as codenames/.cache/swow/strength.csv",
    "usf": "USF free association norms, Appendix A, from "
    "http://w3.usf.edu/FreeAssociation/AppendixA/index.html . Concatenate the eight "
    "'Cue Target Pairs' files into codenames/.cache/usf/appendix_a.csv",
}


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (pinned https URLs)
        return r.read()


def checked(data: bytes, expected: str, label: str) -> bytes:
    """Return bytes only if they match the source's pinned digest."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{label}: sha256 {digest} does not match the pinned {expected}")
    return data


def fetch(name: str) -> Path:
    """Check existing files, fetch missing ones, and return the source's folder."""
    src = SOURCES[name]
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    if src.kind in ("file", "files"):
        missing = []
        for member, filename in src.members.items():
            expected = src.sha256 if src.kind == "file" else FILE_SHA256[filename]
            path = out / filename
            if path.exists():
                checked(path.read_bytes(), expected, str(path))
            else:
                missing.append((member, filename, expected))
        for member, filename, expected in missing:
            url = src.url if src.kind == "file" else src.url + member
            blob = checked(download(url), expected, f"{name}/{member}")
            (out / filename).write_bytes(blob)
        return out
    if src.kind not in ("zip", "tgz"):
        raise ValueError(f"{name}: unsupported source kind {src.kind!r}")
    archive = out / f".source.{src.kind}"
    data = archive.read_bytes() if archive.exists() else download(src.url)
    checked(data, src.sha256, str(archive))
    if src.kind == "zip":
        with zipfile.ZipFile(io.BytesIO(data)) as zipped:
            members = {filename: zipped.read(member) for member, filename in src.members.items()}
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            members = {}
            for member, filename in src.members.items():
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"{name}/{member}: not a file")
                members[filename] = stream.read()
    # The archive digest authenticates these bytes. Local manifests alone cannot.
    for filename, blob in members.items():
        path = out / filename
        if path.exists() and path.read_bytes() != blob:
            raise ValueError(f"{path}: cached bytes differ from the pinned archive")
    if not archive.exists():
        archive.write_bytes(data)
    for filename, blob in members.items():
        path = out / filename
        if not path.exists():
            path.write_bytes(blob)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", choices=[*SOURCES, *MANUAL, "all"])
    args = parser.parse_args()
    names = list(SOURCES) if "all" in args.names else args.names
    for name in names:
        if name in MANUAL:
            print(f"{name}: download by hand. {MANUAL[name]}")
        else:
            print(f"{name}: {fetch(name)}")


if __name__ == "__main__":
    main()
