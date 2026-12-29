"""Read-only verification of the published G04 holdout. Does not select or train models."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from train import SymbolNet, load_weights, predict, metrics
import numpy as np
from PIL import Image
import collect
import external_session as s


def verify_images(root):
    reference = s.read(root/"preview.json")
    collect.verify_pairs()
    s.require(reference["raw"] == collect.fingerprint(collect.HANDWRITING/"raw")
              and reference["reviewed"] == collect.fingerprint(collect.INBOX), "Handwriting changed")
    with TemporaryDirectory() as tmp:
        derived = Path(tmp)
        collect.assemble(data=s.ROOT/"data/hasy8", output=derived)
        with np.load(derived/"verified.npz", allow_pickle=False) as a, \
                np.load(root/"outputs/verified.npz", allow_pickle=False) as b:
            for key in ("images", "labels", "ids", "inputs"):
                np.testing.assert_array_equal(a[key], b[key])
            return b["images"][:, None].astype(float)/255, b["labels"]


def verify_predictions(root, x, y):
    report = root/"outputs/external"
    stats = s.read(report/"results.json")
    summaries = s.rows(report/"summary.csv")
    errors = Counter()
    for code, row in zip(s.CODES, summaries, strict=True):
        group = stats[code]
        s.require(row["编号"] == code, "Summary model")
        np.testing.assert_allclose([float(row[k]) for k in ("平均宏F1","宏F1标准差","平均正确率","正确率标准差")],
                                   [group[k] for k in ("macro_f1","macro_f1_sd","accuracy","accuracy_sd")],
                                   atol=5.1e-7, rtol=0)
        for seed, run in zip(s.SEEDS, group["runs"], strict=True):
            job = f"{code}_{seed}"
            folder = s.RELEASE/"results/runs"/job
            s.require(s.read(folder/"config.json")["best_epoch"] == run["epoch"], job+" epoch")
            model = SymbolNet(code, seed)
            load_weights(model, folder/"best.npz")
            prob = predict(model, x)
            records = s.rows(report/(job+".csv"))
            np.testing.assert_allclose([[float(r[k]) for k in s.SYMBOLS] for r in records],
                                       prob, atol=5.1e-8, rtol=0, err_msg=job)
            np.testing.assert_array_equal([r["prediction"] for r in records],
                                          np.array(s.SYMBOLS)[prob.argmax(1)])
            for k, value in metrics(y, prob).items():
                np.testing.assert_allclose(value, run[k], rtol=0, atol=1e-12, err_msg=job+" "+k)
            errors.update(r["id"] for r in records if r["prediction"] != r["label"])
    return errors


def verify_files(root):
    out = root/"outputs"
    index = s.read(out/"figures/index.json")
    s.require(index["source"] == s.report_hashes(root), "Figure sources")
    files = {"external/"+p:out/"external"/p for p in index["source"]}
    for p, sha in index["files"].items():
        asset = out/"figures"/p
        s.require(s.digest(asset)==sha, p)
        if p.endswith(".png"):
            with Image.open(asset) as im:
                s.require(im.size == (2400,1350), p)
                im.verify()
        files["figures/"+p] = asset
    for job in s.JOBS:
        for name in ("matrix.png", "errors-01.png"):
            s.require(f"figures/{job}/{name}" in files, job+" chart")
    files["figures/index.json"] = out/"figures/index.json"
    files.update({p:root/p for p in ("locked.json","complete.json")})
    files.update({p:s.RELEASE/p for p in ("results/public/results.json","results/audit.json")})
    with ZipFile(out/"G04-external-v1.zip") as package:
        s.require(len(package.namelist()) == len(files) and set(package.namelist()) == set(files), "ZIP index")
        for name, path in files.items():
            s.require(package.read(name) == path.read_bytes(), name)
    return len(files)


def verify():
    root = s.ARCHIVE
    preview = s.verify_snapshot(root)
    s.check_complete(root)
    locked = s.read(root/"locked.json")
    s.require(all(locked[k] == v for k,v in preview.items()), "Protocol changed")
    s.validate_report(root)
    x,y = verify_images(root)
    errors = verify_predictions(root, x, y)
    files = verify_files(root)
    print(f"Verified {len(y)} images, {len(s.JOBS)} runs, {len(y)*len(s.JOBS)} predictions, "
          f"{sum(errors.values())} errors on {len(errors)} images, {files} ZIP entries.")


if __name__ == "__main__":
    verify()
