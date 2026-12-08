"""Tests for human_match.py (no model, no GPU): python -m pytest test_human_match.py"""
import json

import chess

from human_match import HumanGame, save


class ScriptedPlayer:
    """Returns the given moves in order, like ModelPlayer.sample_move."""

    def __init__(self, moves):
        self.moves = list(moves)

    def sample_move(self, prompt):
        return self.moves.pop(0)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_human_move_then_model_reply():
    game = HumanGame(ScriptedPlayer(["e5"]), chess.BLACK, now=FakeClock())
    assert game.human_move("e2e4") is None
    assert game.state()["moves"] == ";1.e4 e5"
    assert game.state()["your_turn"]


def test_illegal_human_move_is_refused_and_nothing_changes():
    game = HumanGame(ScriptedPlayer([]), chess.BLACK, now=FakeClock())
    assert game.human_move("e2e5").startswith("illegal")
    assert game.human_move("zz").startswith("not a move")
    assert game.san_moves == []


def test_model_white_moves_first():
    game = HumanGame(ScriptedPlayer(["d4"]), chess.WHITE, now=FakeClock())
    assert game.san_moves == ["d4"] and game.state()["your_turn"]


def test_model_loses_after_six_illegal_tries():
    game = HumanGame(ScriptedPlayer(["Qh5"] * 6), chess.BLACK, now=FakeClock())
    game.human_move("e2e4")
    assert game.result == "loss" and game.reason == "forfeit_illegal"
    assert game.illegal_log[0]["attempts"] == ["Qh5"] * 6 and not game.illegal_log[0]["played"]


def test_model_recovers_after_illegal_tries():
    game = HumanGame(ScriptedPlayer(["Ke2", "e5"]), chess.BLACK, now=FakeClock())
    game.human_move("e2e4")
    assert game.san_moves == ["e4", "e5"] and game.state()["last_tries"] == ["Ke2"]


def test_clock_and_time_loss():
    clock = FakeClock()
    game = HumanGame(ScriptedPlayer(["e5"]), chess.BLACK, clock=(60.0, 5.0), now=clock)
    clock.t = 20.0
    game.human_move("e2e4")
    assert game.remaining == 45.0 and game.think_s == [20.0]           # 60 - 20 + 5
    clock.t = 70.0                                                      # 50 s more: past the 45 s left
    game.human_move("g1f3")
    assert game.result == "win" and game.reason == "human_time"


def test_checkmate_by_model_and_record():
    game = HumanGame(ScriptedPlayer(["e5", "Qh4#"]), chess.BLACK, now=FakeClock())
    game.human_move("f2f3")
    game.human_move("g2g4")
    assert game.result == "win" and game.reason == "checkmate"
    rec = game.record({"checkpoint": "x"})
    assert rec["model_color"] == "black" and rec["plies"] == 4 and rec["moves"] == ";1.f3 e5 2.g4 Qh4#"
    assert rec["opponent"] == "human" and rec["human_clock"] == "600+5"


def test_resign_and_save_appends(tmp_path):
    game = HumanGame(ScriptedPlayer([]), chess.BLACK, now=FakeClock())
    game.resign()
    out = tmp_path / "games.jsonl"
    first = save(game.record({}), out)
    second = save(game.record({}), out)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert (first["game"], second["game"]) == (0, 1) and lines[0]["reason"] == "human_resigned"
