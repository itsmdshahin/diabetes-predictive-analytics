FROM public.ecr.aws/lambda/python:3.12
RUN dnf install -y libgomp && dnf clean all
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py launch.py gate.json ${LAMBDA_TASK_ROOT}/
CMD ["launch.handler"]
