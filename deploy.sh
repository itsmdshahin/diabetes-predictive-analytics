#!/bin/bash
# Run inside AWS CloudShell (London):  bash deploy.sh
set -euo pipefail
cd "$(dirname "$0")"
export AWS_REGION=eu-west-2 AWS_DEFAULT_REGION=eu-west-2 SAM_CLI_TELEMETRY=0 BUILDX_NO_DEFAULT_ATTESTATIONS=1
STACK=glucose-framework-cw2

echo "== 1. Safety checks"
ARN=$(aws sts get-caller-identity --query Arn --output text)
case "$ARN" in *:root) echo "STOP: signed in as root. Sign in as an IAM user (e.g. cw2-deployer) and run this again."; exit 1;; esac
PLAN=$(aws freetier get-account-plan-state --region us-east-1 --query accountPlanType --output text)
echo "Account plan: $PLAN"
[ "$PLAN" = "FREE" ] || { echo "STOP: the account is not on the Free plan. Nothing was created."; exit 1; }

echo "== 2. Build (nothing is created on AWS)"
sam validate --lint
sam build

echo "== 3. Deploy (check the list, then type y)"
sam deploy --stack-name "$STACK" --region eu-west-2 --resolve-image-repos --resolve-s3 \
  --capabilities CAPABILITY_IAM --confirm-changeset --no-fail-on-empty-changeset
out() { aws cloudformation describe-stacks --stack-name "$STACK" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
URL=$(out Url); BUCKET=$(out ModelBucket)
python3 -c "import boto3" 2>/dev/null || pip3 install --user -q boto3

echo "== 4. Model registry: UK test, safety review, release"
python3 registry.py --bucket "$BUCKET" upload serving/model
read -r -p "Your name, recorded as the reviewer: " REVIEWER
python3 registry.py --bucket "$BUCKET" approve 1.0.0 --reviewer "$REVIEWER"

echo "== 5. Test"
echo "API URL:          $URL"
echo "Lambda function:  $(out FunctionName)"
echo "Retrain function: $(out RetrainFunction)"
echo "Model bucket:     $BUCKET"
echo "State table:      $(out StateTable)"
python3 test_live.py "$URL"
