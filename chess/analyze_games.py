"""Stockfish analysis of saved games (human_match.py / play.py format), for BOTH players.

For every position: Stockfish eval at a fixed depth, from the MODEL's point of view (centipawns, mate = ±MATE_CP).
Per game and per phase (opening < 20 plies, middle 20-59, late 60+): average centipawn loss and blunders
(a move that drops the mover's eval by >= BLUNDER_CP) for the model and for its opponent.
"Lost from" = first ply after which the model's eval stays <= -LOST_CP until the end (where the game was decided).

Usage: python analyze_games.py results/games-human.jsonl [--depth 16] [--out results/analysis-human.json]
"""
import argparse
import json
from pathlib import Path

import chess
import chess.engine

STOCKFISH = "/usr/games/stockfish"
MATE_CP = 2000
CAP_CP = 1000          # cp loss per move is capped, so one mate-in-N swing does not swamp the average
EVAL_CLAMP = 1000      # evals are clamped to +-10 pawns first (as Lichess does): once a game is decided,
                       # mate-in-N vs mate-in-M swings are not counted as mistakes
BLUNDER_CP = 300
LOST_CP = 300
PHASES = {"opening": (0, 20), "middle": (20, 60), "late": (60, 10_000)}


def phase_of(ply):
    return next(name for name, (low, high) in PHASES.items() if low <= ply < high)


def move_losses(evals, model_is_white):
    """evals[i] = model-view eval BEFORE ply i (len plies + 1). -> list of (ply, mover, cp loss) per move.
    The mover's loss = how much the eval dropped from the mover's point of view, >= 0, capped."""
    evals = [max(-EVAL_CLAMP, min(EVAL_CLAMP, value)) for value in evals]
    losses = []
    for ply in range(len(evals) - 1):
        white_to_move = ply % 2 == 0
        mover = "model" if white_to_move == model_is_white else "human"
        sign = 1 if mover == "model" else -1
        drop = sign * (evals[ply] - evals[ply + 1])
        losses.append((ply, mover, min(max(drop, 0), CAP_CP)))
    return losses


def lost_from(evals):
    """First ply index from which every later eval is <= -LOST_CP (model view); None if never."""
    start = None
    for ply, value in enumerate(evals):
        if value <= -LOST_CP:
            start = ply if start is None else start
        else:
            start = None
    return start


def summarize(losses):
    out = {}
    for who in ("model", "human"):
        for name in ["all", *PHASES]:
            picked = [cp for ply, mover, cp in losses if mover == who and (name == "all" or phase_of(ply) == name)]
            out[f"{who}_{name}"] = {"moves": len(picked),
                                    "acpl": round(sum(picked) / len(picked)) if picked else None,
                                    "blunders": sum(cp >= BLUNDER_CP for cp in picked)}
    return out


def parse_game_moves(text):
    board, moves = chess.Board(), []
    for token in text.lstrip(";").split():
        san = token.split(".")[-1]
        if san:
            moves.append(board.push_san(san))
    return moves


def evaluate(engine, board, depth):
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    return info["score"].white().score(mate_score=MATE_CP)


def analyze(game, engine, depth):
    model_is_white = game["model_color"] == "white"
    board = chess.Board()
    sign = 1 if model_is_white else -1
    evals = [sign * evaluate(engine, board, depth)]
    for move in parse_game_moves(game["moves"]):
        board.push(move)
        evals.append(sign * evaluate(engine, board, depth))
    losses = move_losses(evals, model_is_white)
    lost = lost_from(evals)
    worst = sorted([l for l in losses if l[1] == "model"], key=lambda l: -l[2])[:3]
    return {"game": game["game"], "model_color": game["model_color"], "result": game["result"],
            "reason": game["reason"], "plies": game["plies"], "lost_from_ply": lost,
            "lost_from_phase": phase_of(lost) if lost is not None else None,
            "eval_at": {str(p): evals[p] for p in (20, 40, 60, 80) if p < len(evals)},
            "model_worst": [{"ply": p, "move_no": p // 2 + 1, "cp_loss": cp} for p, _, cp in worst],
            **summarize(losses), "evals": evals}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("games", type=Path)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if not args.games.exists():
        parser.error(f"not found: {args.games}")
    games = [json.loads(line) for line in args.games.read_text().splitlines() if line.strip()]
    rows = []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as engine:
        engine.configure({"Threads": 1, "Hash": 256})  # 1 thread: same depth -> same evals on every run
        for game in games:
            rows.append(analyze(game, engine, args.depth))
            r = rows[-1]
            print(json.dumps({k: v for k, v in r.items() if k != "evals"}), flush=True)
    out = args.out or args.games.with_name(f"analysis-{args.games.stem}.json")
    out.write_text(json.dumps({"depth": args.depth, "blunder_cp": BLUNDER_CP, "eval_clamp": EVAL_CLAMP,
                               "threads": 1, "games": rows}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
