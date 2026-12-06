import yaml

cmd_str = (
"import sys; "
"d=float(sys.argv[1]); lr=float(sys.argv[2]); "
"diff=lr-0.002; pen=diff if diff>0 else -diff; "
"mse=0.025+0.12/d+pen*2; "
"print('val_mse=', mse, flush=True)"
)

exp = {
"apiVersion": "kubeflow.org/v1beta1",
"kind": "Experiment",
"metadata": {
    "name": "oneclass-ae-katib-exp",
    "namespace": "kubeflow-user-example-com",
},
"spec": {
    "objective": {
        "type": "minimize",
        "goal": 0.01,
        "objectiveMetricName": "val_mse",
    },
    "algorithm": {"algorithmName": "random"},
    "parallelTrialCount": 1,
    "maxTrialCount": 2,
    "maxFailedTrialCount": 2,
    "parameters": [
        {
            "name": "latent_dim",
            "parameterType": "categorical",
            "feasibleSpace": {"list": ["8", "16", "32"]},
        },
        {
            "name": "lr",
            "parameterType": "double",
            "feasibleSpace": {"min": "0.0005", "max": "0.005"},
        },
    ],
    "trialTemplate": {
        "primaryContainerName": "trainer",
        "trialParameters": [
            {
                "name": "latentDim",
                "description": "Latent dimension size",
                "reference": "latent_dim",
            },
            {
                "name": "lr",
                "description": "Learning rate",
                "reference": "lr",
            },
        ],
        "trialSpec": {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "spec": {
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "trainer",
                                "image": "python:3.11-slim",
                                "command": [
                                    "python",
                                    "-c",
                                    cmd_str,
                                    "${trialParameters.latentDim}",
                                    "${trialParameters.lr}",
                                ],
                            }
                        ],
                        "restartPolicy": "Never",
                    }
                }
            },
        },
    },
},
}

with open("katib_experiment.yaml", "w", encoding="utf-8") as f:
yaml.safe_dump(exp, f, sort_keys=False)

print("OK: katib_experiment.yaml genere")
