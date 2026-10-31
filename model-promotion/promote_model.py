"""Move um alias do MLflow Model Registry para outra versão do modelo.

Variáveis de ambiente (as mesmas que os workflows passam):
    MLFLOW_TRACKING_URI   servidor MLflow
    MLFLOW_MODEL_NAME     nome do modelo registado
    FROM_ALIAS            alias da versão a promover (ex: o SHA do commit, ou "staging")
    TO_ALIAS              alias de destino (ex: "staging", "production")

Opcionais (quality gate, só aplicado quando TO_ALIAS == "production"):
    GATE_TOLERANCE        quanto pior que a produção é aceitável (por defeito 0.005)
    GATE_MIN_MACRO_F1     macro-F1 mínimo quando ainda não há produção (por defeito 0.30)

Se o gate rejeitar o candidato, o script termina com código 1 e o alias NÃO é movido.
"""

import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

# Tags gravadas pelo train_lightgbm.py em cada versão do modelo.
GATE_METRICS = ("validation_macro_f1", "validation_recall_severe_delay")
GATED_ALIAS = "production"
DEFAULT_TOLERANCE = 0.005
DEFAULT_MIN_MACRO_F1 = 0.30


class GateRejected(Exception):
    """O candidato não cumpre o quality gate."""


def read_metrics(version) -> dict[str, float]:
    """Lê as métricas do gate a partir das tags da versão do modelo."""
    missing = [m for m in GATE_METRICS if m not in version.tags]
    if missing:
        raise GateRejected(f"A versão {version.version} não tem as tags {missing}.")
    return {m: float(version.tags[m]) for m in GATE_METRICS}


def current_production(client: MlflowClient, name: str):
    try:
        return client.get_model_version_by_alias(name, GATED_ALIAS)
    except MlflowException:
        return None


def check_gate(client: MlflowClient, name: str, candidate, tolerance: float, min_macro_f1: float) -> list[str]:
    """Levanta GateRejected se o candidato for pior; devolve linhas de log se passar."""
    new = read_metrics(candidate)
    current = current_production(client, name)

    if current is None:
        if new["validation_macro_f1"] < min_macro_f1:
            raise GateRejected(
                f"Sem modelo em produção e macro-F1 {new['validation_macro_f1']:.4f} < mínimo {min_macro_f1}."
            )
        return [f"Sem modelo em produção; candidato acima do mínimo ({min_macro_f1})."]

    if str(current.version) == str(candidate.version):
        return [f"A versão {candidate.version} já está em produção."]

    old = read_metrics(current)
    lines, worse = [], []
    for metric in GATE_METRICS:
        ok = new[metric] >= old[metric] - tolerance
        lines.append(
            f"{metric}: candidato {new[metric]:.4f} vs produção {old[metric]:.4f} "
            f"(tolerância {tolerance}) -> {'OK' if ok else 'PIOR'}"
        )
        if not ok:
            worse.append(metric)
    if worse:
        raise GateRejected("O candidato é pior que a produção em: " + ", ".join(worse) + ".\n" + "\n".join(lines))
    return lines


def promote(
    client: MlflowClient, name: str, from_alias: str, to_alias: str,
    tolerance: float = DEFAULT_TOLERANCE, min_macro_f1: float = DEFAULT_MIN_MACRO_F1,
) -> str:
    """Move to_alias para a versão que tem from_alias. Devolve o número da versão."""
    try:
        candidate = client.get_model_version_by_alias(name, from_alias)
    except MlflowException as error:
        raise GateRejected(f"Não existe versão de '{name}' com o alias '{from_alias}': {error}") from error

    if to_alias == GATED_ALIAS:
        for line in check_gate(client, name, candidate, tolerance, min_macro_f1):
            print(line)

    client.set_registered_model_alias(name, to_alias, candidate.version)
    print(f"Alias '{to_alias}' -> versão {candidate.version} de '{name}' (origem: '{from_alias}').")
    return str(candidate.version)


def main() -> None:
    try:
        name = os.environ["MLFLOW_MODEL_NAME"]
        from_alias, to_alias = os.environ["FROM_ALIAS"], os.environ["TO_ALIAS"]
    except KeyError as missing:
        sys.exit(f"Variável de ambiente em falta: {missing}")

    try:
        promote(
            MlflowClient(), name, from_alias, to_alias,
            tolerance=float(os.environ.get("GATE_TOLERANCE", DEFAULT_TOLERANCE)),
            min_macro_f1=float(os.environ.get("GATE_MIN_MACRO_F1", DEFAULT_MIN_MACRO_F1)),
        )
    except GateRejected as rejection:
        print(f"PROMOÇÃO REJEITADA: {rejection}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()