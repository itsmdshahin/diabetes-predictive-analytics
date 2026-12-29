"""Small Lambda that starts the SageMaker retraining job. The job runs train.py from this same container image."""
import os, time
import boto3


def handler(event, context):
    image = boto3.client("lambda").get_function(FunctionName=context.function_name)["Code"]["ImageUri"]
    version = time.strftime("r%Y%m%d-%H%M%S", time.gmtime()); bucket = os.environ["MODEL_BUCKET"]; name = f"glucose-cw2-{version}"
    boto3.client("sagemaker").create_training_job(
        TrainingJobName=name, RoleArn=os.environ["TRAINING_ROLE"],
        AlgorithmSpecification={"TrainingImage": image, "TrainingInputMode": "File", "ContainerEntrypoint": ["/var/lang/bin/python3", "/var/task/train.py"]},
        InputDataConfig=[{"ChannelName": "training", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/data/", "S3DataDistributionType": "FullyReplicated"}}}],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/training-output/"},
        ResourceConfig={"InstanceType": "ml.m5.large", "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 3600},             # hard cost limit: one hour
        Environment={"MODEL_BUCKET": bucket, "MODEL_VERSION": version})
    return {"training_job": name, "candidate_version": version}
