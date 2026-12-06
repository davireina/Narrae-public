"""Testes do `Delta`: só forma, nenhum grafo envolvido.
"""

import json
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from src.graph import CausalEdgeType, RelationAxis
from src.schemas import EVENT_LABEL, CausalLink, Delta, FactSpec, RelationalChange

ANA, BRUNO, CARTA = uuid4(), uuid4(), uuid4()


def _delta(**overrides) -> Delta:
    base = {"actor_id": ANA, "action": "abre a carta", "time_index": 1}
    base.update(overrides)
    return Delta(**base)


# -- Caminho feliz --------------------------------------------------------


def test_minimal_delta_defaults():
    delta = _delta()
    assert delta.target_ids == []
    assert delta.location_id is None
    assert delta.facts_referenced == []
    assert delta.relational_changes == []


def test_full_delta_from_json_resolves_uuids():
    """Entrada do LLM chega como JSON: UUIDs viram `UUID`, rótulos ficam
    `str`."""
    prior_event, prior_fact = uuid4(), uuid4()
    payload = {
        "actor_id": str(ANA),
        "action": "confronta Bruno",
        "target_ids": [str(BRUNO)],
        "location_id": str(CARTA),
        "time_index": 4,
        "witnesses": [str(BRUNO)],
        "causal_links": [{"from_event": str(prior_event), "edge_type": "enables"}],
        "facts_introduced": [
            {"id": "f_traicao", "content": "Bruno traiu Ana", "about_ids": [str(BRUNO)]}
        ],
        "facts_referenced": [str(prior_fact), "f_traicao"],
        "relational_changes": [
            {
                "source_id": str(ANA),
                "target_id": str(BRUNO),
                "relation_type": "rival_of",
                "axis": "alliance",
                "time_index": 4,
            }
        ],
    }
    delta = Delta.model_validate(payload)
    assert delta.causal_links[0].edge_type is CausalEdgeType.ENABLES
    assert delta.facts_referenced == [prior_fact, "f_traicao"]
    assert delta.relational_changes[0].reason_event == EVENT_LABEL
    assert delta.relational_changes[0].axis is RelationAxis.ALLIANCE


def test_uuid_string_is_uuid_from_python_dict_too():
    """Sem o `BeforeValidator` a string ficaria `str` neste caminho e cairia
    na checagem de rótulo local."""
    fact = uuid4()
    delta = _delta(facts_referenced=[str(fact)])
    assert delta.facts_referenced == [fact]
    assert isinstance(delta.facts_referenced[0], UUID)


def test_retroactive_relational_change_is_valid_shape():
    """Revelação retroativa: transição no passado, causa num evento
    anterior. Forma válida — quem julga é o invariante."""
    old_event = uuid4()
    delta = _delta(
        time_index=9,
        relational_changes=[
            RelationalChange(
                source_id=ANA,
                target_id=BRUNO,
                relation_type="allied_with",
                axis=RelationAxis.ALLIANCE,
                time_index=2,
                reason_event=old_event,
            )
        ],
    )
    assert delta.relational_changes[0].time_index < delta.time_index


# -- Normalização ---------------------------------------------------------


def test_duplicate_references_are_normalized_in_order():
    fact = uuid4()
    delta = _delta(
        target_ids=[BRUNO, BRUNO],
        witnesses=[BRUNO, ANA, BRUNO],
        facts_disclosed=[fact, fact],
    )
    assert delta.target_ids == [BRUNO]
    assert delta.witnesses == [BRUNO, ANA]
    assert delta.facts_disclosed == [fact]


def test_fact_about_ids_normalized():
    fact = FactSpec(id="f", content="x", about_ids=[ANA, ANA])
    assert fact.about_ids == [ANA]


# -- Rejeição -------------------------------------------------------------


def test_repeated_fact_id_rejected():
    with pytest.raises(ValidationError, match="repetido"):
        _delta(
            facts_introduced=[
                FactSpec(id="f", content="a"),
                FactSpec(id="f", content="b"),
            ]
        )


def test_fact_id_cannot_be_event_label():
    with pytest.raises(ValidationError, match=EVENT_LABEL):
        _delta(facts_introduced=[FactSpec(id=EVENT_LABEL, content="a")])


def test_fact_id_cannot_use_agent_prefix():
    """Fatos e agentes dividem o mapa de `Ref` da conversão."""
    with pytest.raises(ValidationError, match="agent:"):
        _delta(facts_introduced=[FactSpec(id="agent:x", content="a")])


def test_reason_event_label_must_be_event():
    with pytest.raises(ValidationError, match="reason_event"):
        _delta(
            facts_introduced=[FactSpec(id="f_x", content="a")],
            relational_changes=[
                RelationalChange(
                    source_id=ANA,
                    target_id=BRUNO,
                    relation_type="resents",
                    axis=RelationAxis.AFFECTION,
                    time_index=1,
                    reason_event="f_x",
                )
            ],
        )


def test_referenced_label_must_be_fact_of_this_delta():
    with pytest.raises(ValidationError, match="facts_referenced"):
        _delta(facts_referenced=["f_inexistente"])


def test_referenced_label_cannot_be_event():
    with pytest.raises(ValidationError, match="facts_referenced"):
        _delta(facts_referenced=[EVENT_LABEL])


def test_causal_link_from_event_rejects_local_label():
    with pytest.raises(ValidationError):
        CausalLink(from_event=EVENT_LABEL)


@pytest.mark.parametrize("field", ["action"])
def test_empty_text_rejected(field):
    with pytest.raises(ValidationError):
        _delta(**{field: ""})


def test_unknown_axis_rejected():
    with pytest.raises(ValidationError):
        RelationalChange(
            source_id=ANA,
            target_id=BRUNO,
            relation_type="x",
            axis="alianca",
            time_index=1,
        )

# -- basis_facts ------------------------------------------------------


def _change(**overrides) -> RelationalChange:
    base = {
        "source_id": ANA,
        "target_id": BRUNO,
        "relation_type": "distrusts",
        "axis": RelationAxis.AFFECTION,
        "time_index": 1,
    }
    base.update(overrides)
    return RelationalChange(**base)


def test_basis_facts_default_empty_and_normalized():
    f = uuid4()
    assert _change().basis_facts == []
    assert _change(basis_facts=[f, str(f), f]).basis_facts == [f]


def test_basis_label_resolves_to_fact_of_this_delta():
    delta = _delta(
        facts_introduced=[FactSpec(id="f_x", content="a")],
        relational_changes=[_change(basis_facts=["f_x"])],
    )
    assert delta.relational_changes[0].basis_facts == ["f_x"]


@pytest.mark.parametrize("label", ["f_inexistente", EVENT_LABEL])
def test_basis_label_must_be_fact_of_this_delta(label):
    with pytest.raises(ValidationError, match="basis_facts"):
        _delta(relational_changes=[_change(basis_facts=[label])])


# -- location_id vazio -------------------------------------------------


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_location_id_is_none_from_json_and_dict(blank):
    """Um provider pode devolver `""` no lugar de `null`. Normalizado,
    não rejeitado — não gasta tentativa de retry."""
    actor = uuid4()
    raw = {"actor_id": str(actor), "action": "age", "time_index": 1, "location_id": blank}

    assert Delta.model_validate(raw).location_id is None
    assert Delta.model_validate_json(json.dumps(raw)).location_id is None


def test_valid_location_id_is_kept():
    place = uuid4()

    assert _delta(location_id=str(place)).location_id == place


def test_garbage_location_id_is_still_rejected():
    """Local que não é id é erro real: continua custando retry."""
    with pytest.raises(ValidationError):
        _delta(location_id="cozinha")
