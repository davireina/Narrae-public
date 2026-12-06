import pytest

from src.registry import EntityRegistry, EntityType


def test_register_new_entity_returns_record_with_uuid():
    registry = EntityRegistry()
    record = registry.register("Maria", EntityType.CHARACTER)

    assert record.name == "Maria"
    assert record.entity_type == EntityType.CHARACTER
    assert record.id is not None


def test_register_is_idempotent_by_exact_name():
    registry = EntityRegistry()
    first = registry.register("Maria", EntityType.CHARACTER)
    second = registry.register("Maria", EntityType.CHARACTER)

    assert first.id == second.id
    assert len(registry) == 1


def test_register_type_mismatch_raises():
    registry = EntityRegistry()
    registry.register("Espada", EntityType.NON_CHARACTER)

    with pytest.raises(ValueError):
        registry.register("Espada", EntityType.CHARACTER)


def test_different_names_get_different_ids():
    registry = EntityRegistry()
    maria = registry.register("Maria", EntityType.CHARACTER)
    espada = registry.register("Espada", EntityType.NON_CHARACTER)

    assert maria.id != espada.id
    assert len(registry) == 2


def test_get_by_id_resolves_registered_entity():
    registry = EntityRegistry()
    record = registry.register("Maria", EntityType.CHARACTER)

    assert registry.get_by_id(record.id) == record


def test_get_by_id_returns_none_for_unknown_id():
    registry = EntityRegistry()
    from uuid import uuid4

    assert registry.get_by_id(uuid4()) is None


def test_get_by_name_resolves_registered_entity():
    registry = EntityRegistry()
    record = registry.register("Maria", EntityType.CHARACTER)

    assert registry.get_by_name("Maria") == record


def test_get_by_name_returns_none_for_unknown_name():
    registry = EntityRegistry()

    assert registry.get_by_name("Ninguém") is None