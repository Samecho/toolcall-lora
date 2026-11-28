import json

from dataset import held_out_cases, training_cases
from inventory import execute, grade


def test_eval_schemas_are_held_out():
    train = training_cases()
    test = held_out_cases()
    assert not {row.family.prefix for row in train} & {row.family.prefix for row in test}
    assert not {row.request for row in train} & {row.request for row in test}
    assert {row.action for row in test} == {"stock", "spec", "none"}


def test_gold_calls_execute():
    for case in training_cases() + held_out_cases():
        flags, label = grade(case, json.dumps(case.expected()))
        assert label == "ok"
        assert flags["execution"]
        assert not flags["false_call"]


def test_valid_json_can_still_have_wrong_arguments():
    case = next(row for row in held_out_cases() if row.action == "stock")
    wrong = case.expected()
    pool = wrong["arguments"]["pool"]
    wrong["arguments"]["pool"] = "available" if pool == "reserved" else "reserved"
    flags, label = grade(case, json.dumps(wrong))
    assert label == "wrong_arguments"
    assert flags["tool"] and not flags["arguments"]
    assert "units" in execute(case.family, wrong)


def test_no_call_error_and_non_json_are_distinct():
    case = next(row for row in held_out_cases() if row.action == "none")
    assert grade(case, "I should check the inventory")[1] == "invalid_json"
    flags, label = grade(case, json.dumps({"tool": case.family.tool("stock"), "arguments": {}}))
    assert label == "false_call"
    assert flags["false_call"]
