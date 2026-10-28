"""Move um alias do MLflow Model Registry. Se o destino for 'production', aplica um quality gate."""
import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

GATE_METRICS = ("validation_macro_f1", "validation_recall_severe_delay")
TOLERANCE = float(os.environ.get("GATE_TOLERANCE", "0.005"))    # quanto pior é aceitável
MIN_MACRO_F1 = float(os.environ.get("GATE_MIN_MACRO_F1", "0.30"))  # piso absoluto (1.º deploy)


def metrics_of(version) -> dict[str, float]:
    return {k: float(version.tags[k]) for k in GATE_METRICS}


def quality_gate(client: MlflowClient, name: str, candidate) -> None:
    new = metrics_of(candidate)
    try:
        current = client.get_model_version_by_alias(name, "production")
    except MlflowException:
        # Ainda não há modelo em produção: só exige um mínimo absoluto.
        if new["validation_macro_f1"] < MIN_MACRO_F1:
            sys.exit(f"GATE FALHOU: macro-F1 {new['validation_macro_f1']:.4f} < mínimo {MIN_MACRO_F1}")
        print("Sem modelo em produção; candidato acima do mínimo.")
        return

    old = metrics_of(current)
    failed = False
    for metric in GATE_METRICS:
        ok = new[metric] >= old[metric] - TOLERANCE
        print(f"{metric}: candidato {new[metric]:.4f} vs produção {old[metric]:.4f} -> {'OK' if ok else 'PIOR'}")
        failed |= not ok
    if failed:
        sys.exit("GATE FALHOU: o candidato é pior que o modelo em produção.")


def main() -> None:
    name = os.environ["MLFLOW_MODEL_NAME"]
    src, dst = os.environ["FROM_ALIAS"], os.environ["TO_ALIAS"]
    client = MlflowClient()
    candidate = client.get_model_version_by_alias(name, src)
    if dst == "production":
        quality_gate(client, name, candidate)
    client.set_registered_model_alias(name, dst, candidate.version)
    print(f"Alias '{dst}' -> versão {candidate.version} (antes em '{src}')")


if __name__ == "__main__":
    main()