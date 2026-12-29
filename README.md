# Cloud AI framework for continuous glucose management
Research prototype of Figure 4.1, London region (eu-west-2). Not a medical device. Use made-up readings only.

| Box in Figure 4.1 | Where it is built |
|---|---|
| Part A: clean, features, split, train, calibrate | `training/train.py` (LightGBM only; the five-model comparison stays in the notebook) |
| UK external test passed? | `training/gate.json` holds the limits, `train.py` measures them, `registry.py` enforces them |
| Approve and release | `registry.py approve`: a named person confirms; SHA-256 values are recorded and checked |
| API Gateway | `template.yaml`: IAM sign-in, TLS, 5 requests per second |
| AWS Lambda | `serving/app.py`: forecast, interval, alert probability |
| Display (demo only) | `preview/`: opening the API address in a browser shows a page that runs three made-up examples on AWS |
| DynamoDB | adaptive interval state under a hashed reference, deleted about 30 days after last use |
| S3 + registry | versioned, KMS-encrypted bucket: `candidates/`, `releases/`, `registry/`, `data/` |
| SageMaker | `training/launch.py` starts a job limited to one hour. The monthly schedule is OFF |
| CloudWatch | alarms for errors, coverage (< 85%), drift (mean alpha < 0.03) and lost state |

## Choices that the report does not specify
- Release limits: UK RMSE at most 24.4 (30 min) and 38.9 (60 min), adaptive coverage 88-92%, every UK patient at
  least 85%, at least 85% of low episodes caught. Version 1.0.0 passes. Change them in `gate.json`.
- KMS uses the AWS-managed keys, which have no monthly fee. "Signed model version" means a recorded reviewer plus
  SHA-256 checks, not a KMS digital signature.
- The CGM device or app, and a real display for patients and staff, are outside the code. `test_live.py` plays the device.
- Any signed-in caller with permission can send any patient_ref. A real service must tie each caller to its patients.

## Demo page
`index.html` runs the same model files in the browser on three made-up examples, with the fixed 90% range. It does not
use AWS. The page in `preview/` does: it is public, but `POST /forecast` accepts only signed requests. Show it locally with `python demo/preview.py`. `demo/check.py` checks
that the browser version gives the same answers as `serving/app.py`.

## Test on this computer
    pip install -r training/requirements.txt "moto[s3,dynamodb]"
    python test_framework.py

## Deploy (AWS CloudShell, London, signed in as an IAM user)
    git clone https://github.com/itsmdshahin/diabetes-predictive-analytics.git && cd diabetes-predictive-analytics && bash deploy.sh

## Retrain once (optional, uses credits)
Upload the seven cohort folders from `3_Glucose-ML-collection` to `data/`, then start the Retrain function:

    aws s3 sync 3_Glucose-ML-collection s3://MODEL_BUCKET/data/ --exclude "*" --include "*-extracted-glucose-files/*.csv"
    aws lambda invoke --function-name RETRAIN_FUNCTION /dev/stdout
    python3 registry.py --bucket MODEL_BUCKET status

## Delete everything after marking
    bash teardown.sh

## Data
Trained on public data collected by the [Glucose-ML project](https://github.com/Augmented-Health-Lab/Glucose-ML-Project).
No patient readings are stored in this repository.
