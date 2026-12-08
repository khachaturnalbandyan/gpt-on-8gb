"""Play the chess GPT yourself, on a board in your browser. Every finished game is saved.

The model plays exactly as in the Stockfish games (play.py): it gets the game so far as text,
writes its move character by character (temperature 0.7), an illegal move gets --retries more tries, and after
that it loses. It has no clock; the human plays on --clock (default 10 + 5).

Runs on the CPU by default (no GPU needed for one move at a time).

Usage:
    python human_match.py runs/chess-50m-3m-lr3e-4/ckpt_h12.pt [--port 8765] [--clock 600+5] [--temperature 0 --retry-temperature 0.7]
then open http://127.0.0.1:8765 . Games are appended to results/games-human.jsonl (same fields as play.py,
plus the human's clock), so analyze_games.py reads them unchanged.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from play import ModelPlayer, load_model, model_turn, parse_clock  # noqa: E402
from prepare_chess import format_game  # noqa: E402

PAGE = HERE / "board.html"
DEFAULT_OUT = HERE / "results" / "games-human.jsonl"
TEMPERATURE = 0.7      # same as the Stockfish matches (default; --temperature 0 = its most likely move)
RETRIES = 5            # first try + 5 retries = 6, then the model loses


class HumanGame:
    """One game: the human moves through human_move(), the model answers at once. Pure logic, no I/O."""

    def __init__(self, player, model_color, retries=RETRIES, clock=(600.0, 5.0), now=time.monotonic):
        self.player, self.model_color, self.retries = player, model_color, retries
        self.base, self.increment = clock
        self.now = now
        self.board = chess.Board()
        self.san_moves, self.illegal_log, self.think_s = [], [], []
        self.remaining = self.base
        self.result = self.reason = None
        self.last_tries = []                       # the model's illegal tries on its last turn (shown on the page)
        self.turn_started = self.now()
        if self.board.turn == self.model_color:
            self._model_reply()

    @property
    def over(self):
        return self.result is not None

    def clock_now(self):
        """The human's remaining seconds right now (counts down only on their turn)."""
        if self.over or self.board.turn == self.model_color:
            return self.remaining
        return self.remaining - (self.now() - self.turn_started)

    def human_move(self, uci):
        """Play the human's move (UCI, e.g. 'e2e4', 'e7e8q'). Returns an error text, or None if it was played."""
        if self.over:
            return "the game is over"
        if self.board.turn == self.model_color:
            return "not your turn"
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return f"not a move: {uci!r}"
        if not self.board.is_legal(move):
            return f"illegal: {uci}"
        spent = self.now() - self.turn_started
        self.remaining -= spent
        if self.remaining <= 0:
            self.remaining = 0.0
            self._finish("model", "human_time")
            return None
        self.remaining += self.increment
        self.think_s.append(round(spent, 1))
        self._push(move)
        if not self._check_end():
            self._model_reply()
        return None

    def resign(self):
        if not self.over:
            self.remaining = self.clock_now()
            self._finish("model", "human_resigned")

    def _push(self, move):
        self.san_moves.append(self.board.san(move))
        self.board.push(move)

    def _check_end(self):
        outcome = self.board.outcome(claim_draw=True)
        if not outcome:
            return False
        winner = None if outcome.winner is None else ("model" if outcome.winner == self.model_color else "human")
        self._finish(winner, outcome.termination.name.lower())
        return True

    def _model_reply(self):
        move, illegal = model_turn(self.player, self.board, self.san_moves, self.retries)
        self.last_tries = illegal
        if illegal:
            self.illegal_log.append({"ply": len(self.san_moves), "fen": self.board.fen(), "attempts": illegal,
                                     "played": move is not None})
        if move is None:
            self._finish("human", "forfeit_illegal")
            return
        self._push(move)
        self._check_end()
        self.turn_started = self.now()

    def _finish(self, winner, reason):
        self.result = {"model": "win", "human": "loss", None: "draw"}[winner]   # from the model's side, like play.py
        self.reason = reason

    def state(self):
        return {"fen": self.board.fen(), "moves": format_game(self.san_moves),
                "human_color": "black" if self.model_color == chess.WHITE else "white",
                "your_turn": not self.over and self.board.turn != self.model_color,
                "clock": round(max(0.0, self.clock_now()), 1), "result": self.result, "reason": self.reason,
                "last_tries": self.last_tries, "last_move": self.board.peek().uci() if self.board.move_stack else None,
                "legal": [m.uci() for m in self.board.legal_moves] if not self.over else []}

    def record(self, info):
        """The finished game in play.py's format (model's point of view) + the human's clock."""
        color = self.model_color
        return {**info, "opponent": "human", "model_color": "white" if color == chess.WHITE else "black",
                "result": self.result, "reason": self.reason, "plies": len(self.san_moves),
                "model_moves": sum(1 for p in range(len(self.san_moves)) if (p % 2 == 0) == (color == chess.WHITE)),
                "illegal_turns": len(self.illegal_log), "illegal": self.illegal_log,
                "moves": format_game(self.san_moves), "human_clock": f"{self.base:g}+{self.increment:g}",
                "human_clock_left": round(self.remaining, 1), "human_think_s": self.think_s}


def save(record, path):
    """Append one finished game (JSON line); its index is the number of games already in the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    index = sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0
    record = {**record, "game": index, "finished_at": datetime.now().isoformat(timespec="seconds")}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def make_handler(new_player, info, out, clock):
    """HTTP handler bound to one current game. Local only (127.0.0.1)."""
    current = {"game": None, "saved": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):        # keep the terminal quiet
            pass

        def _send(self, code, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _state(self, error=None):
            game = current["game"]
            if game and game.over and not current["saved"]:
                saved = save(game.record(info), out)
                current["saved"] = True
                print(f"game {saved['game']}: model {saved['result']} ({saved['reason']}), {saved['plies']} plies")
            body = game.state() if game else {"fen": None}
            body["error"] = error
            self._send(200, json.dumps(body))

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self._state()
            else:
                self._send(404, "{}")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, json.dumps({"error": "bad json"}))
            game = current["game"]
            if self.path == "/new":
                if game and not game.over:
                    return self._state("finish or resign the current game first")
                color = chess.BLACK if data.get("human") == "white" else chess.WHITE    # the model's colour
                current.update(game=HumanGame(new_player(), color, clock=clock), saved=False)
                return self._state()
            if not game:
                return self._state("start a game first")
            if self.path == "/move":
                return self._state(game.human_move(str(data.get("uci", ""))))
            if self.path == "/resign":
                game.resign()
                return self._state()
            self._send(404, "{}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--clock", default="600+5", help="the human's clock, seconds+increment")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--retry-temperature", type=float, default=None,
                        help="temperature for retries after an illegal move (default: --temperature)")
    args = parser.parse_args()
    if not args.checkpoint.exists():
        parser.error(f"not found: {args.checkpoint}")
    clock = parse_clock(args.clock)
    model, vocab, state = load_model(args.checkpoint, args.device)
    generator = torch.Generator().manual_seed(args.seed)
    info = {"checkpoint": str(args.checkpoint), "step": state.get("step"), "minutes": state.get("minutes"),
            "temperature": args.temperature,
            "retry_temperature": args.temperature if args.retry_temperature is None else args.retry_temperature,
            "retries": RETRIES}
    new_player = lambda: ModelPlayer(model, vocab, args.device, args.temperature, generator,  # noqa: E731
                                     args.retry_temperature)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(new_player, info, args.out, clock))
    print(f"open http://127.0.0.1:{args.port}  (games → {args.out})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
