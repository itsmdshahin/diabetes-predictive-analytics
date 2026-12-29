#!/bin/bash
# Deletes the whole framework from AWS, including all models, data and patient state:  bash teardown.sh
set -euo pipefail
export AWS_REGION=eu-west-2 AWS_DEFAULT_REGION=eu-west-2 SAM_CLI_TELEMETRY=0
STACK=glucose-framework-cw2
BUCKET=$(aws cloudformation describe-stacks --stack-name "$STACK" --query "Stacks[0].Outputs[?OutputKey=='ModelBucket'].OutputValue" --output text)
[ -n "$BUCKET" ] && [ "$BUCKET" != "None" ] || { echo "STOP: model bucket not found"; exit 1; }
read -r -p "This permanently deletes stack $STACK and everything in $BUCKET. Type delete: " A
[ "$A" = "delete" ] || { echo "Nothing deleted."; exit 1; }
python3 -c "import boto3,sys; boto3.resource('s3').Bucket(sys.argv[1]).object_versions.delete()" "$BUCKET"
sam delete --stack-name "$STACK" --region eu-west-2 --no-prompts
echo "Deleted. Check for leftovers in ECR, S3 (aws-sam-cli-managed-default) and SageMaker."
