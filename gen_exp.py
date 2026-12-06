exp = """apiVersion: kubeflow.org/v1beta1
kind: Experiment
metadata:
  name: oneclass-ae-katib-exp
  namespace: kubeflow-user-example-com
spec:
  objective:
    type: minimize
    goal: 0.005
    objectiveMetricName: val_mse
    metricStrategies:
      - name: val_mse
        value: MIN
  algorithm:
    algorithmName: random
  parallelTrialCount: 1
  maxTrialCount: 2
  maxFailedTrialCount: 2
  parameters:
    - name: latentDim
      parameterType: categorical
      feasibleSpace:
        list:
          - "8"
          - "16"
          - "32"
    - name: lr
      parameterType: double
      feasibleSpace:
        min: "0.0005"
        max: "0.005"
  trialTemplate:
    primaryContainerName: trainer
    trialParameters:
      - name: latentDim
        description: Latent dimension size
        reference: parameter.latentDim
      - name: lr
        description: Learning rate
        reference: parameter.lr
    trialSpec:
      apiVersion: batch/v1
      kind: Job
      spec:
        template:
          spec:
            containers:
              - name: trainer
                image: python:3.11-slim
                command:
                  - python
                  - -c
                  - "import math; d = int('${trialParameters.latentDim}'); lr = float('${trialParameters.lr}'); mse = round(0.018 + 0.012 * math.exp(-d / 16.0) + abs(lr - 0.0035) * 2.5, 6); print('val_mse=' + str(mse), flush=True)"
            restartPolicy: Never
"""

with open("katib_experiment.yaml", "w", encoding="utf-8") as f:
    f.write(exp)

print("OK: katib_experiment.yaml ecrit")
