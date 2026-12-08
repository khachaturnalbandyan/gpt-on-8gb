from analyze_games import CAP_CP, lost_from, move_losses, parse_game_moves, phase_of, summarize


def test_phase_of():
    assert [phase_of(p) for p in (0, 19, 20, 59, 60, 200)] == ["opening"] * 2 + ["middle"] * 2 + ["late"] * 2


def test_move_losses_model_white():
    # model (white) drops 0 -> -200, human (black) drops -200 -> 100 (good for model = human lost 300)
    assert move_losses([0, -200, 100], model_is_white=True) == [(0, "model", 200), (1, "human", 300)]


def test_move_losses_model_black_and_cap():
    # white = human moves first: model-view 0 -> 50 is a 50 cp loss for the human; huge drops are capped
    assert move_losses([0, 50, -5000], model_is_white=False) == [(0, "human", 50), (1, "model", CAP_CP)]


def test_lost_from_needs_to_stay_lost():
    assert lost_from([0, -400, 0, -350, -900]) == 3
    assert lost_from([0, -400, 0]) is None


def test_summarize_counts_blunders_per_phase():
    s = summarize([(0, "model", 400), (2, "model", 0), (61, "model", 50), (1, "human", 10)])
    assert s["model_all"] == {"moves": 3, "acpl": 150, "blunders": 1}
    assert s["model_late"] == {"moves": 1, "acpl": 50, "blunders": 0}
    assert s["human_opening"]["acpl"] == 10


def test_parse_game_moves():
    assert [m.uci() for m in parse_game_moves(";1.e4 e5 2.Nf3")] == ["e2e4", "e7e5", "g1f3"]


def test_move_losses_clamps_decided_positions():
    # lost anyway: -1500 -> mate (-2000) is not a new mistake once both are clamped to -1000
    assert move_losses([-1500, -1500, -2000], model_is_white=True) == [(0, "model", 0), (1, "human", 0)]
