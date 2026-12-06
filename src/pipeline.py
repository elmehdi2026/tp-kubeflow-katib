import json
from kfp import compiler, dsl
from ae_model import run_katib_like_tuning_and_eval


@dsl.component(base_image="python:3.11-slim")
def step_1_prepare_data(target_digit: int = 0) -> str:
    return f"Étape 1 OK : filtrage One-Class sur la classe '{target_digit}'."


@dsl.component(base_image="python:3.11-slim")
def step_2_katib_tuning(data_status: str) -> str:
    return f"Étape 2 OK : recherche hyperparamètres Katib après [{data_status}]."


@dsl.component(base_image="python:3.11-slim")
def step_3_evaluate_model(tuning_status: str) -> str:
    return f"Étape 3 OK : évaluation finale sur le jeu de test après [{tuning_status}]."


@dsl.pipeline(name="oneclass-autoencoder-pipeline")
def autoencoder_oneclass_pipeline(target_digit: int = 0):
    t1 = step_1_prepare_data(target_digit=target_digit)
    t2 = step_2_katib_tuning(data_status=t1.output)
    step_3_evaluate_model(tuning_status=t2.output)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=autoencoder_oneclass_pipeline,
        package_path="/tmp/pipeline.yaml",
    )
    results = run_katib_like_tuning_and_eval("/tmp/results.json")
    print("Pipeline compilé : /tmp/pipeline.yaml")
    print("Résultats :", json.dumps(results, indent=2))