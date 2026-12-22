"""Fetch the public input data for PC-8166 into ../data and check every file's sha256
against the SOURCE.txt kept in each data folder. Run from W/code: python download_data.py"""
import hashlib, os, re, shutil, sys, urllib.parse, urllib.request, zipfile

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
PPLUS = ("PantheonPlusSH0ES/DataRelease", "82af1443540fa9e046c317545c9b93cbbad573f8")
DESI = ("CobayaSampler/bao_data", "bb0c1c9009dc76d1391300e169e8df38fd1096db", "desi_bao_dr2")
CORAS_URL = "https://www.dropbox.com/sh/3nebvt1lskxshtu/AAByegavgA_-l1x118tZkaSAa?dl=1"
CORAS_FILES = ["cartesian_grid_velocity_zCMB.dat", "cartesian_grid_density_zCMB.dat"]


def expected(folder):
    out = {}
    for line in open(os.path.join(DATA, folder, "SOURCE.txt")):
        m = re.match(r"^([0-9a-f]{64})  (\S.*)$", line.rstrip("\n"))
        if m and m.group(2) != "SOURCE.txt":
            out[m.group(2)] = m.group(1)
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "openrsi-pc8166-download"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(dest + ".part", dest)


def github_file(repo, commit, path, dest):
    q = urllib.parse.quote(path)
    fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{q}", dest)
    with open(dest, "rb") as f:
        lfs = f.read(40).startswith(b"version https://git-lfs")
    if lfs:  # large files are stored with Git LFS
        fetch(f"https://media.githubusercontent.com/media/{repo}/{commit}/{q}", dest)


def check(folder, name, want):
    got = sha(os.path.join(DATA, folder, name))
    ok = got == want
    print(("ok   " if ok else "FAIL ") + f"{folder}/{name}")
    return ok


def main():
    bad = 0
    folder = "pantheonplus_release"
    for name, want in expected(folder).items():
        dest = os.path.join(DATA, folder, name)
        if not os.path.exists(dest):
            github_file(*PPLUS, name.replace("__", "/"), dest)
        bad += not check(folder, name, want)
    folder = "desi_dr2_bao_cobaya"
    for name, want in expected(folder).items():
        dest = os.path.join(DATA, folder, name)
        if not os.path.exists(dest):
            github_file(DESI[0], DESI[1], f"{DESI[2]}/{name}", dest)
        bad += not check(folder, name, want)
    folder = "coras_2mrs_lilow_nusser2021"
    exp = expected(folder)
    d = os.path.join(DATA, folder)
    if not all(os.path.exists(os.path.join(d, n)) for n in CORAS_FILES):
        z = os.path.join(d, "CORAS_data.zip")
        if not os.path.exists(z):
            fetch(CORAS_URL, z)
        bad += not check(folder, "CORAS_data.zip", exp["CORAS_data.zip"])
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                if os.path.basename(member) in CORAS_FILES:
                    with zf.open(member) as src, open(os.path.join(d, os.path.basename(member)), "wb") as dst:
                        shutil.copyfileobj(src, dst)
    for n in CORAS_FILES:
        bad += not check(folder, n, exp[n])
    print("all files match SOURCE.txt" if bad == 0 else f"{bad} file(s) failed the sha256 check")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
