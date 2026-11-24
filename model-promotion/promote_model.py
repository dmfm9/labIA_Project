"""Move um alias do MLflow Model Registry para outra versão do modelo.

Variáveis de ambiente obrigatórias:
    MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME
    FROM_ALIAS, TO_ALIAS       (não são precisas com ROLLBACK=true)

Modos:
    CHECK_ONLY=true       corre o gate mas não move nenhum alias
    ROLLBACK=true         repõe "production" na versão guardada em "previous"
    RESET_REFERENCE=true  usa o candidato como nova referência (mudança de metodologia)

Quality gate (só quando TO_ALIAS == "production"), configurável (vazio = valor por defeito):
    GATE_TOLERANCE           queda máxima de macro-F1/recall/kappa face à referência (0.005)
    GATE_LOGLOSS_TOLERANCE   subida máxima do log-loss face à referência (0.02)
    GATE_MIN_MACRO_F1        macro-F1 mínimo quando ainda não há produção (0.30)
    GATE_MIN_SEVERE_RECALL   floor opcional de recall severe_delay (sem valor = desativado)
    GATE_MAX_LATENCY_RATIO   latência máxima como múltiplo da produção (3.0)
    GATE_MAX_MODEL_MB        tamanho máximo do modelo; 0 desativa (300)
    GATE_REQUIRE_COMPARABLE  rejeita se a validação for diferente (true)

As métricas vêm do RUN do MLflow (fonte de verdade); as tags só servem de alternativa.
O candidato é comparado com o MELHOR valor já aceite (tags gate_reference_*), e não com o
modelo atual, para a tolerância não se acumular.

Se o gate rejeitar o candidato, o script termina com código 1 e o alias NÃO é movido.
"""

import getpass
import os
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

# métrica -> "maior é melhor?"
QUALITY_METRICS = {
    "validation_macro_f1": True,
    "validation_recall_severe_delay": True,
    "validation_quadratic_kappa": True,
    "validation_log_loss": False,
}
CORE_METRICS = ("validation_macro_f1", "validation_recall_severe_delay")  # obrigatórias
LATENCY_METRIC = "validation_predict_seconds"
SIZE_METRIC = "model_size_mb"
ALL_METRICS = (*QUALITY_METRICS, LATENCY_METRIC, SIZE_METRIC)
CONTEXT_KEYS = ("val_rows", "train_rows", "data_manifest_sha256", "model_type")

GATED_ALIAS = "production"
PREVIOUS_ALIAS = "previous"
REFERENCE_PREFIX = "gate_reference_"
MAX_TAG = 4000


class GateRejected(Exception):
    """O candidato não cumpre o quality gate (ou a operação não é possível)."""


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if raw == "" else raw in ("1", "true", "yes")


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


@dataclass
class GateConfig:
    tolerance: float = 0.005
    min_macro_f1: float = 0.30
    min_severe_recall: float | None = None
    logloss_tolerance: float = 0.02
    max_latency_ratio: float = 3.0
    max_model_mb: float = 300.0
    require_comparable: bool = True

    @classmethod
    def from_env(cls) -> "GateConfig":
        d = cls()
        raw_min_severe_recall = os.environ.get("GATE_MIN_SEVERE_RECALL", "").strip()
        min_severe_recall = float(raw_min_severe_recall) if raw_min_severe_recall else None
        if min_severe_recall is not None and not 0 <= min_severe_recall <= 1:
            raise ValueError("GATE_MIN_SEVERE_RECALL tem de estar entre 0 e 1.")
        return cls(
            tolerance=env_float("GATE_TOLERANCE", d.tolerance),
            min_macro_f1=env_float("GATE_MIN_MACRO_F1", d.min_macro_f1),
            min_severe_recall=min_severe_recall,
            logloss_tolerance=env_float("GATE_LOGLOSS_TOLERANCE", d.logloss_tolerance),
            max_latency_ratio=env_float("GATE_MAX_LATENCY_RATIO", d.max_latency_ratio),
            max_model_mb=env_float("GATE_MAX_MODEL_MB", d.max_model_mb),
            require_comparable=env_flag("GATE_REQUIRE_COMPARABLE", d.require_comparable),
        )


# --- Leitura de métricas e contexto ----------------------------------------------------

def read_metrics(client: MlflowClient, version) -> dict[str, float]:
    """Métricas do run (fonte de verdade); as tags só servem de alternativa."""
    from_run = {}
    if version.run_id:
        try:
            from_run = client.get_run(version.run_id).data.metrics
        except MlflowException:
            pass
    metrics = {}
    for name in ALL_METRICS:
        if name in from_run:
            metrics[name] = float(from_run[name])
        elif name in version.tags:
            try:
                metrics[name] = float(version.tags[name])
            except ValueError:
                pass
    missing = [m for m in CORE_METRICS if m not in metrics]
    if missing:
        raise GateRejected(f"A versão {version.version} não tem as tags nem as métricas do run: {missing}.")
    return metrics


def read_context(client: MlflowClient, version) -> dict[str, str]:
    """Parâmetros que dizem se duas versões são comparáveis (validação, dados, modelo)."""
    context = {}
    if version.run_id:
        try:
            run = client.get_run(version.run_id)
            context.update({k: v for k, v in run.data.params.items() if k in CONTEXT_KEYS})
            if "model_type" in run.data.tags:
                context["model_type"] = run.data.tags["model_type"]
        except MlflowException:
            pass
    for key in CONTEXT_KEYS:
        if key not in context and key in version.tags:
            context[key] = version.tags[key]
    return context


def reference(client: MlflowClient, version) -> dict[str, float]:
    """Melhor valor aceite até esta versão. Sem tag, usa o próprio valor da versão."""
    own = read_metrics(client, version)
    result = {}
    for metric in QUALITY_METRICS:
        tag = version.tags.get(f"{REFERENCE_PREFIX}{metric}")
        if tag is not None:
            result[metric] = float(tag)
        elif metric in own:
            result[metric] = own[metric]
    return result


def current_production(client: MlflowClient, name: str):
    try:
        return client.get_model_version_by_alias(name, GATED_ALIAS)
    except MlflowException:
        return None


# --- Gate -----------------------------------------------------------------------------

def check_comparable(new_ctx: dict, old_ctx: dict, cfg: GateConfig) -> tuple[list[str], bool]:
    """Devolve (linhas de log, comparável?). Rejeita se a validação for diferente."""
    lines, problems, unknown = [], [], False
    for key in ("val_rows", "data_manifest_sha256"):
        a, b = new_ctx.get(key), old_ctx.get(key)
        if a is None or b is None:
            unknown = True
            lines.append(f"AVISO {key}: sem dados para comparar.")
        elif a != b:
            problems.append(f"{key}: candidato {a} vs produção {b}")
    if problems:
        message = ("Métricas não comparáveis (validação diferente): " + "; ".join(problems)
                   + ". Use RESET_REFERENCE=true se a mudança for intencional.")
        if cfg.require_comparable:
            raise GateRejected(message)
        lines.append("AVISO " + message)
    a, b = new_ctx.get("train_rows"), old_ctx.get("train_rows")
    if a and b and a != b:
        lines.append(f"INFO train_rows: candidato {a} vs produção {b} (não bloqueia).")
    return lines, not problems and not unknown


def check_gate(
    client: MlflowClient, name: str, candidate, cfg: GateConfig, reset_reference: bool = False,
) -> list[str]:
    """Levanta GateRejected se o candidato for pior; devolve linhas de relatório se passar."""
    new = read_metrics(client, candidate)
    lines, failures = [], []

    size = new.get(SIZE_METRIC)
    if size is not None and cfg.max_model_mb > 0:
        ok = size <= cfg.max_model_mb
        lines.append(f"{SIZE_METRIC}: {size:.1f} MB (limite {cfg.max_model_mb:.0f}) -> {'OK' if ok else 'GRANDE DEMAIS'}")
        if not ok:
            failures.append(SIZE_METRIC)

    if cfg.min_severe_recall is not None:
        recall = new["validation_recall_severe_delay"]
        ok = recall >= cfg.min_severe_recall
        lines.append(
            f"validation_recall_severe_delay: {recall:.4f} "
            f"(mínimo {cfg.min_severe_recall:.4f}) -> {'OK' if ok else 'ABAIXO DO MÍNIMO'}"
        )
        if not ok:
            failures.append("validation_recall_severe_delay_minimum")

    current = current_production(client, name)
    if current is None or reset_reference:
        if new["validation_macro_f1"] < cfg.min_macro_f1:
            motivo = "Sem modelo em produção" if current is None else "Referência reposta"
            raise GateRejected(
                f"{motivo} e macro-F1 {new['validation_macro_f1']:.4f} < mínimo {cfg.min_macro_f1}."
            )
        if failures:
            raise GateRejected("O candidato não cumpre: " + ", ".join(failures) + ".\n" + "\n".join(lines))
        return lines + [f"Sem comparação com referência; candidato acima do mínimo ({cfg.min_macro_f1})."]

    if str(current.version) == str(candidate.version):
        return [f"A versão {candidate.version} já está em produção."]

    comparable_lines, comparable = check_comparable(
        read_context(client, candidate), read_context(client, current), cfg,
    )
    lines += comparable_lines

    old = reference(client, current)
    for metric, higher in QUALITY_METRICS.items():
        if metric not in new or metric not in old:
            continue  # métrica nova que a versão antiga não tem: ignora
        tol = cfg.tolerance if higher else cfg.logloss_tolerance
        ok = new[metric] >= old[metric] - tol if higher else new[metric] <= old[metric] + tol
        lines.append(
            f"{metric}: candidato {new[metric]:.4f} vs melhor aceite {old[metric]:.4f} "
            f"(tolerância {tol}) -> {'OK' if ok else 'PIOR'}"
        )
        if not ok:
            failures.append(metric)

    current_metrics = read_metrics(client, current)
    if comparable and LATENCY_METRIC in new and current_metrics.get(LATENCY_METRIC, 0) > 0:
        limit = cfg.max_latency_ratio * current_metrics[LATENCY_METRIC]
        ok = new[LATENCY_METRIC] <= limit
        lines.append(
            f"{LATENCY_METRIC}: candidato {new[LATENCY_METRIC]:.2f}s vs produção "
            f"{current_metrics[LATENCY_METRIC]:.2f}s (máx. {cfg.max_latency_ratio}x) -> {'OK' if ok else 'LENTO'}"
        )
        if not ok:
            failures.append(LATENCY_METRIC)

    if failures:
        raise GateRejected("O candidato é pior que a referência em: " + ", ".join(failures) + ".\n" + "\n".join(lines))
    return lines


# --- Auditoria ------------------------------------------------------------------------

def workflow_run_url() -> str:
    server, repo, run = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"{server}/{repo}/actions/runs/{run}" if server and repo and run else "local"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_audit(client, name, version, from_alias, to_alias, verdict, lines, previous=None) -> None:
    """Quem promoveu, quando, a partir de quê, em que workflow e porque passou."""
    prefix = f"{to_alias}_"
    report = "\n".join(lines)[:MAX_TAG]
    tags = {
        f"{prefix}promoted_at": now(),
        f"{prefix}promoted_by": os.environ.get("GITHUB_ACTOR") or getpass.getuser(),
        f"{prefix}promoted_from": from_alias,
        f"{prefix}workflow_run": workflow_run_url(),
        f"{prefix}gate": verdict,
        f"{prefix}gate_report": report or "sem gate",
    }
    if previous is not None:  # um passo repetido não pode apagar a versão anterior
        tags[f"{prefix}previous_version"] = str(previous)
    for key, value in tags.items():
        client.set_model_version_tag(name, version.version, key, value)
    if version.run_id and report:  # melhor esforço: nunca deve impedir a promoção
        try:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            client.log_text(version.run_id, report, f"gate/{to_alias}_{stamp}.txt")
        except Exception as error:
            print(f"AVISO: não foi possível guardar o relatório como artefacto: {error}", file=sys.stderr)


def record_rejection(client, name, version, reason: str) -> None:
    try:
        client.set_model_version_tag(name, version.version, "last_gate_rejection_at", now())
        client.set_model_version_tag(name, version.version, "last_gate_rejection_reason", reason[:MAX_TAG])
        client.set_model_version_tag(name, version.version, "last_gate_rejection_run", workflow_run_url())
    except MlflowException as error:
        print(f"AVISO: não foi possível registar a rejeição: {error}", file=sys.stderr)


# --- Promoção e rollback ----------------------------------------------------------------

def promote(
    client: MlflowClient, name: str, from_alias: str, to_alias: str,
    check_only: bool = False, reset_reference: bool = False, config: GateConfig | None = None,
) -> str:
    """Move to_alias para a versão que tem from_alias. Devolve o número da versão."""
    cfg = config or GateConfig()

    try:
        candidate = client.get_model_version_by_alias(name, from_alias)
    except MlflowException as error:
        raise GateRejected(f"Não existe versão de '{name}' com o alias '{from_alias}': {error}") from error

    verdict, lines, previous = "sem_gate", [], None
    if to_alias == GATED_ALIAS:
        try:
            lines = check_gate(client, name, candidate, cfg, reset_reference)
        except GateRejected as rejection:
            record_rejection(client, name, candidate, str(rejection))
            raise
        for line in lines:
            print(line)
        if check_only:
            print("CHECK_ONLY: gate aprovado; nenhum alias foi movido.")
            return str(candidate.version)

        current = current_production(client, name)
        new = read_metrics(client, candidate)
        ref = new if (current is None or reset_reference) else reference(client, current)
        verdict = "primeiro_deploy" if current is None else "referencia_reposta" if reset_reference else "aprovado"

        if current is not None and str(current.version) != str(candidate.version):
            previous = current.version
            client.set_registered_model_alias(name, PREVIOUS_ALIAS, previous)

        # High-water mark: a referência só melhora (ou é reposta de propósito).
        for metric, higher in QUALITY_METRICS.items():
            if metric in new:
                best = (max if higher else min)(ref.get(metric, new[metric]), new[metric])
                client.set_model_version_tag(name, candidate.version, f"{REFERENCE_PREFIX}{metric}", f"{best:.6f}")

    client.set_registered_model_alias(name, to_alias, candidate.version)
    record_audit(client, name, candidate, from_alias, to_alias, verdict, lines, previous)
    print(f"Alias '{to_alias}' -> versão {candidate.version} de '{name}' (origem: '{from_alias}').")
    return str(candidate.version)


def rollback(client: MlflowClient, name: str) -> str:
    """Repõe 'production' na versão 'previous' e troca os dois. Devolve o git_sha reposto."""
    try:
        previous = client.get_model_version_by_alias(name, PREVIOUS_ALIAS)
    except MlflowException as error:
        raise GateRejected(f"Não existe o alias '{PREVIOUS_ALIAS}': nada para repor.") from error
    current = current_production(client, name)
    client.set_registered_model_alias(name, GATED_ALIAS, previous.version)
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS_ALIAS, current.version)  # permite desfazer
    record_audit(client, name, previous, PREVIOUS_ALIAS, GATED_ALIAS, "rollback", ["Rollback manual."],
                 current.version if current else None)
    sha = previous.tags.get("git_sha", "")
    print(f"ROLLBACK: '{GATED_ALIAS}' -> versão {previous.version} (git_sha {sha}).")
    return sha


def write_output(key: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{key}={value}\n")


def main() -> None:
    try:
        name = os.environ["MLFLOW_MODEL_NAME"]
        if env_flag("ROLLBACK"):
            from_alias = to_alias = None
        else:
            from_alias, to_alias = os.environ["FROM_ALIAS"], os.environ["TO_ALIAS"]
    except KeyError as missing:
        sys.exit(f"Variável de ambiente em falta: {missing}")

    client = MlflowClient()
    try:
        if env_flag("ROLLBACK"):
            write_output("git_sha", rollback(client, name))
        else:
            promote(
                client, name, from_alias, to_alias,
                check_only=env_flag("CHECK_ONLY"),
                reset_reference=env_flag("RESET_REFERENCE"),
                config=GateConfig.from_env(),
            )
    except GateRejected as rejection:
        print(f"REJEITADO: {rejection}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()