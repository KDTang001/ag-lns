from io import StringIO


def test_archived_solver_import():
    from ag_lns.solvers import solve_ag_lns
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.solvers.dyna_solver import solve_dyna_search

    assert solve_dyna_lns is solve_ag_lns
    assert solve_dyna_search is not solve_ag_lns


def test_paper_method_set_and_archived_labels():
    from scripts._result_labels import load_results
    from scripts.build_journal_paper_assets import METHOD_ORDER

    labels = load_results(StringIO('{"Frozen DyNA-LNS (UU)": 1, "DyNA-Search": 2}'))
    assert labels == {"AG-LNS (UU)": 1, "DyNA-Search": 2}
    assert "AG-LNS (UU)" in METHOD_ORDER
    assert "DyNA-Search" not in METHOD_ORDER
    assert len(set(METHOD_ORDER)) == 14
