"""Model registry on S3: "UK external test passed?" -> clinical safety review -> release (Figure 4.1).

  python3 registry.py --bucket B upload serving/model      # add a model folder as a candidate
  python3 registry.py --bucket B status                    # list candidates and the live version
  python3 registry.py --bucket B approve 1.0.0 --reviewer "Name"   # release, or roll back to, a version
"""
import argparse, hashlib, json, os, sys, time
import boto3


def approve(s3, bucket, v, reviewer, ask=input):
    get = lambda k: s3.get_object(Bucket=bucket, Key=k)["Body"].read()
    raw = get(f"candidates/{v}/manifest.json"); files = {}
    for f, sha in json.loads(raw)["files"].items():
        files[f] = get(f"candidates/{v}/{f}")
        if hashlib.sha256(files[f]).hexdigest() != sha: sys.exit(f"STOP: {f} was changed after training")
    M = json.loads(files["metrics.json"])
    for c, ok in M["gate"]["checks"].items(): print("PASS" if ok else "FAIL", c)
    if not all(M["gate"]["checks"].values()): sys.exit("STOP: UK external test failed. Retrain; this version cannot be released.")
    if ask(f'Safety review: type "approve {v}" to release this version to the API: ').strip() != f"approve {v}": sys.exit("Not released.")
    for f, data in {**files, "manifest.json": raw}.items(): s3.put_object(Bucket=bucket, Key=f"releases/{v}/{f}", Body=data)
    s3.put_object(Bucket=bucket, Key="registry/approved.json", ContentType="application/json", Body=json.dumps(
        {"version": v, "manifest_sha256": hashlib.sha256(raw).hexdigest(), "reviewer": reviewer, "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    print(f"Released {v}. Running containers pick it up within 5 minutes.")


def upload(s3, bucket, folder):
    man = json.load(open(f"{folder}/manifest.json")); v = man["version"]
    for f in [*man["files"], "manifest.json"]: s3.upload_file(os.path.join(folder, f), bucket, f"candidates/{v}/{f}")
    print("Uploaded candidate", v)


def status(s3, bucket):
    r = s3.list_objects_v2(Bucket=bucket, Prefix="candidates/", Delimiter="/")
    for p in r.get("CommonPrefixes", []):
        k = p["Prefix"]; M = json.loads(s3.get_object(Bucket=bucket, Key=k + "metrics.json")["Body"].read())
        print(k.split("/")[1], "| UK test passed:", M["gate"]["passed"], "| RMSE 30:", round(M["rmse_30"], 2), "| adaptive coverage 30:", round(M["adaptive_coverage_30"], 1))
    try: print("LIVE:", s3.get_object(Bucket=bucket, Key="registry/approved.json")["Body"].read().decode())
    except s3.exceptions.NoSuchKey: print("LIVE: version packed in the container (nothing approved yet)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bucket", required=True); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("upload").add_argument("folder"); sub.add_parser("status")
    p = sub.add_parser("approve"); p.add_argument("version"); p.add_argument("--reviewer", required=True)
    a = ap.parse_args(); s3 = boto3.client("s3")
    if a.cmd == "upload": upload(s3, a.bucket, a.folder)
    elif a.cmd == "status": status(s3, a.bucket)
    else: approve(s3, a.bucket, a.version, a.reviewer)
