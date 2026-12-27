"""Write the folds of scikit-learn that the fold words of a recipe must give.

Run: python scripts/generate_fold_rules_fixture.py
The file `examples/fixtures/split/fold_rules_sklearn.v1.json` is read by the tests of
`dag-ml-core`. Rows are numbers from 0. A case with groups and a word that reads none shares
out one row for each group, in the order of the first rows, with the most frequent class.
"""

import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    LeaveOneOut,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
)

CLASSES = list("bbabcabbcaabbbcabcabbab")
GROUPS = [12, 3, 12, 7, 3, 3, 1, 7, 40, 1, 12, 12, 9, 9, 40, 2, 3, 12, 2, 7, 5, 5, 40]


def splitter(params):
    options = {name: value for name, value in params.items() if name != "kind"}
    repeated = options.get("n_repeats", 1) > 1
    if repeated:
        options.pop("shuffle", None)
    else:
        options.pop("n_repeats", None)
    return {
        "kfold": RepeatedKFold if repeated else KFold,
        "stratified_kfold": RepeatedStratifiedKFold if repeated else StratifiedKFold,
        "group_kfold": GroupKFold,
        "leave_one_out": LeaveOneOut,
        "leave_one_group_out": LeaveOneGroupOut,
        "shuffle_split": ShuffleSplit,
    }[params["kind"]](**options)


def case(rows, params, classes=False, grouped=False):
    groups = GROUPS[:rows] if grouped else list(range(rows))
    # `leave_one_group_out` and `group_kfold` read the rows, the others one row for each group.
    reads_groups = "group" in params["kind"]
    elements = list(range(rows)) if reads_groups else list(dict.fromkeys(groups))
    members = [[row] if reads_groups else [i for i in range(rows) if groups[i] == name] for row, name in enumerate(elements)]
    names = np.array(CLASSES[:rows])
    y = [min(set(names[m]), key=lambda c, m=m: (-list(names[m]).count(c), c)) for m in members]
    made = splitter(params).split(np.zeros((len(elements), 1)), y, groups if reads_groups else None)
    folds = [sorted(row for element in held for row in members[element]) for _, held in made]
    return {
        "rows": rows,
        "params": params,
        "classes": CLASSES[:rows] if classes else None,
        "groups": GROUPS[:rows] if grouped else None,
        "validation": [[int(row) for row in fold] for fold in folds],
    }


CASES = [
    case(23, {"kind": "kfold"}),
    case(23, {"kind": "kfold", "n_splits": 4}),
    case(23, {"kind": "kfold", "n_splits": 4, "shuffle": True, "random_state": 7}),
    case(17, {"kind": "kfold", "n_splits": 3, "n_repeats": 3, "random_state": 11}),
    case(23, {"kind": "kfold", "n_splits": 3}, grouped=True),
    case(23, {"kind": "kfold", "n_splits": 3, "shuffle": True, "random_state": 5}, grouped=True),
    case(23, {"kind": "stratified_kfold", "n_splits": 4}, classes=True),
    case(23, {"kind": "stratified_kfold", "n_splits": 4, "shuffle": True, "random_state": 3}, classes=True),
    case(23, {"kind": "stratified_kfold", "n_splits": 3, "n_repeats": 2, "random_state": 9}, classes=True),
    case(23, {"kind": "stratified_kfold", "n_splits": 2}, classes=True, grouped=True),
    case(23, {"kind": "group_kfold", "n_splits": 3}, grouped=True),
    case(20, {"kind": "group_kfold", "n_splits": 5}, grouped=True),
    case(6, {"kind": "leave_one_out"}),
    case(23, {"kind": "leave_one_out"}, grouped=True),
    case(23, {"kind": "leave_one_group_out"}, grouped=True),
    case(23, {"kind": "shuffle_split", "random_state": 2}),
    case(23, {"kind": "shuffle_split", "n_splits": 3, "test_size": 0.3, "random_state": 4}),
    case(23, {"kind": "shuffle_split", "n_splits": 1, "test_size": 0.25, "random_state": 4}, grouped=True),
]

if __name__ == "__main__":
    target = Path(__file__).parents[1] / "examples/fixtures/split/fold_rules_sklearn.v1.json"
    lines = ",\n".join("  " + json.dumps(one) for one in CASES)
    target.write_text(f'{{"scikit_learn": "{sklearn.__version__}", "cases": [\n{lines}\n]}}\n', encoding="utf-8")
