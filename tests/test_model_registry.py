"""Testes do quality gate (promote_model.py) e do registo do modelo pelo treino.

Usam um MLflow com base de dados SQLite temporária: é o modo suportado pelo MLflow para o
Model Registry, com aliases, e não precisa de servidor.
"""

import importlib.util
from pathlib import Path

import pytest
from mlflow import MlflowClient

PROMOTE_PATH = Path(__file__).resolve().parents[1] / "model-promotion" / "promote_model.py"
NAME = "flight-delay-model"


def load_promote_module():
    # A pasta chama-se "model-promotion" (com hífen), por isso não se pode fazer "import" normal.
    spec = importlib.util.spec_from_file_location("promote_model", PROMOTE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


promote_model = load_promote_module()


def sqlite_uri(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


@pytest.fixture
def client(tmp_path):
    uri = sqlite_uri(tmp_path)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(NAME)
    return client


def add_version(client, alias, macro_f1=0.60, severe_recall=0.50, tags=True):
    """Cria uma versão (sem modelo real) com as tags que o treino grava."""
    version = client.create_model_version(NAME, source="dummy-source")
    if tags:
        client.set_model_version_tag(NAME, version.version, "validation_macro_f1", f"{macro_f1:.6f}")
        client.set_model_version_tag(NAME, version.version, "validation_recall_severe_delay", f"{severe_recall:.6f}")
    client.set_registered_model_alias(NAME, alias, version.version)
    return version.version


def alias_version(client, alias):
    return client.get_model_version_by_alias(NAME, alias).version


def test_promotion_to_staging_moves_the_alias_without_applying_the_gate(client):
    candidate = add_version(client, "abc123", macro_f1=0.01)  # péssimo, mas staging não tem gate

    promote_model.promote(client, NAME, "abc123", "staging")

    assert alias_version(client, "staging") == candidate


def test_first_production_deploy_needs_the_minimum_macro_f1(client):
    add_version(client, "abc123", macro_f1=0.10)

    with pytest.raises(promote_model.GateRejected, match="Sem modelo em produção"):
        promote_model.promote(client, NAME, "abc123", "production",
                              config=promote_model.GateConfig(min_macro_f1=0.30))

    with pytest.raises(Exception):  # o alias não pode ter sido criado
        client.get_model_version_by_alias(NAME, "production")


def test_first_production_deploy_passes_above_the_minimum(client):
    candidate = add_version(client, "abc123", macro_f1=0.55)

    promote_model.promote(client, NAME, "abc123", "production",
                          config=promote_model.GateConfig(min_macro_f1=0.30))

    assert alias_version(client, "production") == candidate


def test_optional_severe_recall_floor_rejects_a_candidate(client):
    add_version(client, "candidate", macro_f1=0.55, severe_recall=0.50)

    with pytest.raises(promote_model.GateRejected, match="validation_recall_severe_delay_minimum"):
        promote_model.promote(
            client,
            NAME,
            "candidate",
            "production",
            config=promote_model.GateConfig(min_macro_f1=0.30, min_severe_recall=0.60),
        )


def test_better_candidate_replaces_production(client):
    add_version(client, "production", macro_f1=0.60, severe_recall=0.50)
    better = add_version(client, "staging", macro_f1=0.65, severe_recall=0.55)

    promote_model.promote(client, NAME, "staging", "production")

    assert alias_version(client, "production") == better


def test_worse_macro_f1_is_rejected_and_production_is_unchanged(client):
    current = add_version(client, "production", macro_f1=0.60, severe_recall=0.50)
    add_version(client, "staging", macro_f1=0.50, severe_recall=0.50)

    with pytest.raises(promote_model.GateRejected, match="validation_macro_f1"):
        promote_model.promote(client, NAME, "staging", "production")

    assert alias_version(client, "production") == current


def test_collapse_of_severe_delay_recall_is_rejected_even_if_macro_f1_improves(client):
    current = add_version(client, "production", macro_f1=0.60, severe_recall=0.50)
    add_version(client, "staging", macro_f1=0.65, severe_recall=0.30)

    with pytest.raises(promote_model.GateRejected, match="validation_recall_severe_delay"):
        promote_model.promote(client, NAME, "staging", "production")

    assert alias_version(client, "production") == current


def test_small_drop_within_tolerance_is_accepted(client):
    add_version(client, "production", macro_f1=0.600, severe_recall=0.500)
    candidate = add_version(client, "staging", macro_f1=0.597, severe_recall=0.498)

    promote_model.promote(client, NAME, "staging", "production",
                          config=promote_model.GateConfig(tolerance=0.005))

    assert alias_version(client, "production") == candidate


def test_candidate_without_gate_tags_is_rejected(client):
    add_version(client, "production")
    add_version(client, "staging", tags=False)

    with pytest.raises(promote_model.GateRejected, match="não tem as tags"):
        promote_model.promote(client, NAME, "staging", "production")


def test_unknown_source_alias_gives_a_clear_error(client):
    with pytest.raises(promote_model.GateRejected, match="não-existe"):
        promote_model.promote(client, NAME, "não-existe", "staging")


def test_command_line_exits_with_error_when_the_gate_rejects(client, tmp_path, monkeypatch):
    add_version(client, "production", macro_f1=0.60)
    add_version(client, "staging", macro_f1=0.40)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", sqlite_uri(tmp_path))
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", sqlite_uri(tmp_path))
    monkeypatch.setenv("MLFLOW_MODEL_NAME", NAME)
    monkeypatch.setenv("FROM_ALIAS", "staging")
    monkeypatch.setenv("TO_ALIAS", "production")

    # Código de saída diferente de 0 é o que faz o passo do workflow falhar.
    with pytest.raises(SystemExit) as exit_info:
        promote_model.main()

    assert exit_info.value.code == 1


def test_command_line_requires_its_environment(monkeypatch):
    for name in ("MLFLOW_MODEL_NAME", "FROM_ALIAS", "TO_ALIAS"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(SystemExit, match="em falta"):
        promote_model.main()
        
def tag(client, alias, key):
    return client.get_model_version_by_alias(NAME, alias).tags[key]


# rollback 

def test_promotion_saves_the_old_production_as_previous(client):
    old = add_version(client, "production", macro_f1=0.60)
    new = add_version(client, "staging", macro_f1=0.62)

    promote_model.promote(client, NAME, "staging", "production")

    assert alias_version(client, "production") == new
    assert alias_version(client, "previous") == old


def test_repeating_a_promotion_does_not_overwrite_previous(client):
    old = add_version(client, "production", macro_f1=0.60)
    add_version(client, "staging", macro_f1=0.62)

    promote_model.promote(client, NAME, "staging", "production")
    promote_model.promote(client, NAME, "staging", "production")

    assert alias_version(client, "previous") == old


def test_rollback_restores_previous_and_swaps_the_aliases(client):
    old = add_version(client, "production", macro_f1=0.60)
    new = add_version(client, "staging", macro_f1=0.62)
    client.set_model_version_tag(NAME, old, "git_sha", "oldsha")
    promote_model.promote(client, NAME, "staging", "production")

    sha = promote_model.rollback(client, NAME)

    assert sha == "oldsha"
    assert alias_version(client, "production") == old
    assert alias_version(client, "previous") == new


def test_rollback_without_previous_gives_a_clear_error(client):
    add_version(client, "production")

    with pytest.raises(promote_model.GateRejected, match="previous"):
        promote_model.rollback(client, NAME)


def test_command_line_rollback_writes_the_sha_to_github_output(client, tmp_path, monkeypatch):
    old = add_version(client, "production", macro_f1=0.60)
    add_version(client, "staging", macro_f1=0.62)
    client.set_model_version_tag(NAME, old, "git_sha", "oldsha")
    promote_model.promote(client, NAME, "staging", "production")
    output = tmp_path / "github_output"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", sqlite_uri(tmp_path))
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", sqlite_uri(tmp_path))
    monkeypatch.setenv("MLFLOW_MODEL_NAME", NAME)
    monkeypatch.setenv("ROLLBACK", "true")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    promote_model.main()

    assert "git_sha=oldsha" in output.read_text()
    assert alias_version(client, "production") == old


# A tolerância não se acumula 

def test_tolerance_does_not_accumulate_across_promotions(client):
    add_version(client, "production", macro_f1=0.600, severe_recall=0.500)
    add_version(client, "staging", macro_f1=0.596, severe_recall=0.496)
    promote_model.promote(client, NAME, "staging", "production")  

    third = add_version(client, "candidate", macro_f1=0.592, severe_recall=0.492)  

    with pytest.raises(promote_model.GateRejected):
        promote_model.promote(client, NAME, "candidate", "production")
    assert alias_version(client, "production") != third


def test_promotion_records_the_best_reference(client):
    add_version(client, "production", macro_f1=0.600, severe_recall=0.500)
    candidate = add_version(client, "staging", macro_f1=0.598, severe_recall=0.499)

    promote_model.promote(client, NAME, "staging", "production")

    tags = client.get_model_version(NAME, candidate).tags
    assert float(tags["gate_reference_validation_macro_f1"]) == pytest.approx(0.600)
    assert float(tags["gate_reference_validation_recall_severe_delay"]) == pytest.approx(0.500)


def test_reference_rises_when_the_candidate_is_better(client):
    add_version(client, "production", macro_f1=0.600)
    candidate = add_version(client, "staging", macro_f1=0.650)

    promote_model.promote(client, NAME, "staging", "production")

    tags = client.get_model_version(NAME, candidate).tags
    assert float(tags["gate_reference_validation_macro_f1"]) == pytest.approx(0.650)


def test_reset_reference_accepts_a_candidate_below_the_old_reference(client):
    add_version(client, "production", macro_f1=0.60)
    new = add_version(client, "staging", macro_f1=0.40)

    promote_model.promote(client, NAME, "staging", "production", reset_reference=True)

    assert alias_version(client, "production") == new
    assert float(tag(client, "production", "gate_reference_validation_macro_f1")) == pytest.approx(0.40)


# Workflow 3

def test_check_only_runs_the_gate_without_moving_any_alias(client):
    old = add_version(client, "production", macro_f1=0.60)
    add_version(client, "staging", macro_f1=0.65)

    promote_model.promote(client, NAME, "staging", "production", check_only=True)

    assert alias_version(client, "production") == old
    with pytest.raises(Exception):
        client.get_model_version_by_alias(NAME, "previous")


def test_check_only_still_rejects_a_worse_candidate(client):
    add_version(client, "production", macro_f1=0.60)
    add_version(client, "staging", macro_f1=0.40)

    with pytest.raises(promote_model.GateRejected):
        promote_model.promote(client, NAME, "staging", "production", check_only=True)

