"""Goldens from the SDK 1.10.0 ordered JSON template expansion.

The literals come from independent installed-wheel observations. Host
presets, Python callables and live estimators are outside this JSON profile.
"""

import dag_ml
import pytest

PROFILE = "ordered-python-v1"
UNIFORM = {"distribution": "uniform", "from": 0, "to": 1, "num": 4}


@pytest.mark.parametrize(
    ("spec", "seed", "expected"),
    [
        (
            {"_sample_": UNIFORM},
            42,
            [0.639426798458, 0.0250107552227, 0.275029318369, 0.223210738149],
        ),
        (
            {"_sample_": UNIFORM, "_seed_": 42, "count": 0},
            199,
            [0.639426798458, 0.0250107552227, 0.275029318369, 0.223210738149],
        ),
        (
            {"_sample_": UNIFORM, "_seed_": 0},
            42,
            [0.844421851525, 0.75795440294, 0.420571580831, 0.258916750293],
        ),
        (
            {
                "_sample_": {
                    "distribution": "log_uniform",
                    "from": 0.001,
                    "to": 2,
                    "num": 3,
                }
            },
            42,
            [0.12905268413, 0.00120937574213, 0.00808872423777],
        ),
        (
            {"_sample_": {"distribution": "normal", "mean": 2, "std": 0.75, "num": 3}},
            3,
            [2.07103102872, 2.93751828581, 1.30146622421],
        ),
        (
            {
                "_sample_": {
                    "distribution": "choice",
                    "values": ["A", "B", "C"],
                    "num": 7,
                }
            },
            42,
            ["C", "A", "A", "C", "B", "A", "A"],
        ),
    ],
)
def test_seeded_samples_preserve_exact_values_and_occurrences(
    spec, seed, expected
) -> None:
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=seed)
    assert result["profile"] == PROFILE
    assert result["seed"] == seed
    assert result["total_count"] == len(expected)
    assert result["variants"] == [
        {"index": index, "value": value, "choices": [{"_sample_": value}]}
        for index, value in enumerate(expected)
    ]


@pytest.mark.parametrize(
    ("spec", "seed", "expected"),
    [
        ({"_or_": ["A", "B", "C", "D"], "count": 2}, 42, ["A", "D"]),
        (
            {"_or_": ["A", "B", "C", "D"], "count": 2, "_weights_": [1, 0, 0, 9]},
            0,
            ["D", "A"],
        ),
        (
            {"_or_": ["A", "B", "C", "D"], "count": 3, "_weights_": [1, 0, 0, 0]},
            0,
            ["A", "C", "B"],
        ),
        ({"_or_": ["A", "A", "B"], "count": 2, "_weights_": [1, 1, 0]}, 42, ["A", "A"]),
        (
            {"_or_": ["A", "B", "C"], "pick": 3, "_exclude_": [["A", "B"]]},
            42,
            [["A", "B", "C"]],
        ),
        (
            {
                "_or_": ["A", "B", "C", "D"],
                "pick": 2,
                "_exclude_": [["A", "C"]],
                "count": 2,
            },
            42,
            [["A", "B"], ["C", "D"]],
        ),
    ],
)
def test_counted_or_samples_in_order_after_exclusions(spec, seed, expected) -> None:
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=seed)
    assert result["variants"] == [
        {"index": index, "value": value, "choices": [{"_or_": value}]}
        for index, value in enumerate(expected)
    ]
    assert (
        result["total_count"]
        == dag_ml.count_template(spec, profile=PROFILE, seed=seed)
        == len(expected)
    )


def test_exact_count_uses_exclusion_survivors_and_retains_equal_values() -> None:
    # The SDK 1.10.0 count estimate was 3; both identical AB survivors remain.
    spec = {"_or_": ["A", "A", "B"], "pick": 2, "_exclude_": [["A"]]}
    assert dag_ml.count_template(spec, profile=PROFILE, seed=42) == 2
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=42)
    assert result["total_count"] == 2
    assert result["variants"] == [
        {"index": 0, "value": ["A", "B"], "choices": [{"_or_": ["A", "B"]}]},
        {"index": 1, "value": ["A", "B"], "choices": [{"_or_": ["A", "B"]}]},
    ]


def test_ordered_nested_product_and_paging() -> None:
    spec = {"z": [{"_or_": [1, 2]}, 10], "a": {"_or_": ["x", "y"]}}
    expected = [
        {
            "index": 0,
            "value": {"z": [1, 10], "a": "x"},
            "choices": [{"_or_": 1}, {"_or_": "x"}],
        },
        {
            "index": 1,
            "value": {"z": [1, 10], "a": "y"},
            "choices": [{"_or_": 1}, {"_or_": "y"}],
        },
        {
            "index": 2,
            "value": {"z": [2, 10], "a": "x"},
            "choices": [{"_or_": 2}, {"_or_": "x"}],
        },
        {
            "index": 3,
            "value": {"z": [2, 10], "a": "y"},
            "choices": [{"_or_": 2}, {"_or_": "y"}],
        },
    ]
    full = dag_ml.expand_template(spec, profile=PROFILE, seed=42)
    assert full["variants"] == expected
    assert all(list(item["value"]) == ["z", "a"] for item in full["variants"])
    page = dag_ml.expand_template(spec, profile=PROFILE, seed=42, start=1, stop=3)
    assert (
        page["total_count"]
        == dag_ml.count_template(spec, profile=PROFILE, seed=42)
        == 4
    )
    assert page["variants"] == expected[1:3]


def test_nested_sample_nodes_restart_the_call_seed() -> None:
    sample = {"_sample_": UNIFORM, "count": 2}
    spec = {"one": sample, "two": sample}
    first, second = 0.639426798458, 0.0250107552227
    values = [(first, first), (first, second), (second, first), (second, second)]
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=42)
    assert result["variants"] == [
        {
            "index": index,
            "value": {"one": one, "two": two},
            "choices": [{"_sample_": one}, {"_sample_": two}],
        }
        for index, (one, two) in enumerate(values)
    ]


def test_parent_seed_does_not_replace_the_child_call_seed() -> None:
    spec = {"_or_": [{"_sample_": UNIFORM, "count": 2}], "_seed_": 99, "count": 1}
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=42)
    assert result["variants"] == [
        {"index": 0, "value": 0.0250107552227, "choices": [{"_or_": 0.0250107552227}]},
    ]


def test_nested_or_keeps_the_historical_shallow_choice_trace() -> None:
    spec = {"_or_": [{"params": {"x": {"_or_": [1, 2]}}}, {"params": {"x": 3}}]}
    result = dag_ml.expand_template(spec, profile=PROFILE, seed=42)
    assert result["variants"] == [
        {
            "index": index,
            "value": {"params": {"x": value}},
            "choices": [{"_or_": {"params": {"x": value}}}],
        }
        for index, value in enumerate((1, 2, 3))
    ]


@pytest.mark.parametrize(
    ("spec", "field"),
    [
        ({"_or_": ["A", "B", "C"], "_weights_": [2], "count": 1}, r"(?i)weights?"),
        (
            {"_or_": ["A", "B", "C"], "_weights_": [1, 2, 3], "pick": 2, "count": 1},
            r"(?i)weights?|pick",
        ),
        (
            {"_sample_": {"distribution": "log_uniform", "from": 0, "to": 2, "num": 3}},
            r"(?i)log.uniform|from",
        ),
        ({"_sample_": {"distribution": "unknown", "num": 1}}, r"(?i)distribution"),
    ],
)
def test_invalid_generator_input_refuses_on_its_field(spec, field) -> None:
    with pytest.raises(ValueError, match=field):
        dag_ml.expand_template(spec, profile=PROFILE, seed=42)


def test_unknown_template_profile_refuses_instead_of_using_another_generator() -> None:
    with pytest.raises(ValueError, match=r"(?i)profile"):
        dag_ml.expand_template({"_or_": ["A", "B"]}, profile="unknown", seed=42)


def test_constraint_equality_preserves_typed_occurrences_and_large_ids() -> None:
    projected = {"host": 4, "key": 1.0}
    above = 2**53 + 1
    plan = dag_ml.OrderedTemplate(
        {"_or_": [projected, 1, True, above, 2**53, 7], "pick": 2,
         "_exclude_": [[1, 7], [float(2**53), 7]]},
        profile=PROFILE, constraint_key="key",
    )
    pairs = [row["value"] for row in plan.page()["variants"]]
    assert len(pairs) == 11
    assert pairs[0][0] == projected
    assert type(pairs[0][1]) is int
    assert pairs[1][1] is True
    assert [pair for pair in pairs if pair[-1] == 7] == [[above, 7]]
    plain = dag_ml.OrderedTemplate(
        {"_or_": [projected, 7], "pick": 2, "_mutex_": [[1, 7]]}, profile=PROFILE,
    )
    assert plain.page()["variants"][0]["value"] == [projected, 7]


def test_mixed_choices_refuse_even_outside_the_requested_page() -> None:
    mixed = {"x": 1, "_or_": [{"a": 1}, "B"]}
    with pytest.raises(ValueError, match="Got: B"):
        dag_ml.expand_template(mixed, profile=PROFILE, start=0, stop=1)
    with pytest.raises(ValueError, match="mixed dict"):
        dag_ml.count_template(mixed, profile=PROFILE)


@pytest.mark.parametrize("spec", [
    {"_or_": ["A", "B", "C", "D"], "count": 5},
    {"_range_": [2, 5], "count": 4},
    {"_chain_": [1, 2, 3, 4, 5], "count": 4},
])
def test_deterministic_search_and_independent_reservoir_replay(spec) -> None:
    a = dag_ml.OrderedTemplate(spec, profile=PROFILE, entropy=42)
    b = dag_ml.OrderedTemplate(spec, profile=PROFILE, entropy=123)
    assert a.page() == b.page()
    assert a.page()["entropy"] == 0
    assert a.reservoir_seed == 42
    assert a.reservoir(2) != b.reservoir(2)
    replay = dag_ml.OrderedTemplate(spec, profile=PROFILE, entropy=a.reservoir_seed)
    assert replay.reservoir(2) == a.reservoir(2)


@pytest.mark.parametrize("value", [True, "1", 1.0])
def test_ordered_template_rejects_non_integer_controls(value) -> None:
    plan = dag_ml.OrderedTemplate({"_or_": [1, 2]}, profile=PROFILE)
    with pytest.raises(ValueError, match="seed"):
        dag_ml.OrderedTemplate(1, profile=PROFILE, seed=value)
    with pytest.raises(ValueError, match="integer"):
        plan.page(value)
    with pytest.raises(ValueError, match="integer"):
        plan.page(stop=value)
    with pytest.raises(ValueError, match="integer"):
        plan.reservoir(value)
