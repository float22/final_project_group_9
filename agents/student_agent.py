
"""Student agent: edit ONLY this file."""

from agents.agent import Agent
from store import register_agent
from helpers import (
    Move, get_valid_moves, execute_move, check_winner,
    check_endgame, random_move, copy_state, top_view
)
from constants import *

import numpy as np
import time
import random


MAX_DEPTH = 2
TIME_CAP = 1.5
TIME_MARGIN = 0.5
WIN_SCORE = 10000

OUTOFTIME = 0

class BoardState:

    def __init__(self, board, reserves, player, opponent, plies, nonObstructedLines = None):
        self.plies = plies
        self.board = board
        self.reserves = reserves
        self.player = player
        self.opponent = opponent

        if nonObstructedLines is None:
            self.computeLineObstruction()
        else:
            self.nonObstructedLines = nonObstructedLines

    def computeLineObstruction(self):
        lines = []
        for r in range(4):
            lines.append([(r, c) for c in range(4)])

        # Columns
        for c in range(4):
            lines.append([(r, c) for r in range(4)])

        # Diagonals
        lines.append([(i, i) for i in range(4)])        
        lines.append([(i, 3 - i) for i in range(4)])

        #make sure they're not obstructed
        self.nonObstructedLines = []
        for line in lines:
            obstructed = False
            for r, c in line:
                if np.all(self.board[r, c, :] == 3):
                    obstructed = True
                    continue
                if obstructed:
                    continue
            if obstructed:
                continue
            self.nonObstructedLines.append(line)



    def evaluateState(self):
        return self.basic_heuristic()
        #return self.ljubliana_heuristic()


    def ljubliana_heuristic(self):
        #TODO
        pass

    def basic_heuristic(self):

        last_mover = 3 - self.player
        winner = check_winner(self.board, last_mover)

        if winner == 1:
            return 10000 if self.player == 1 else -10000
        elif winner == 2:
            return 10000 if self.player == 2 else -10000

        # Layer weights
        # w0 = 1
        # w1 = 2
        # w2 = 3

        # Piece-count weights
        count_weights = {
            1: 1,
            2: 5,
            3: 25,
            4: 1000000
        }

        # Piece-size weights
        piece_weights = {
            'S': 5,
            'M': 10,
            'L': 15,
        }

        def evaluate_line(cells):

            layer_score = 0

            #for layer, weight in enumerate([w0, w1, w2]):

            p1_count = 0
            p2_count = 0

            p1_sizescore = 0
            p2_sizescore = 0

            for r, c in cells:

                controller = self.board[r, c, 2]
                if controller != 0:
                    if controller == 1:
                        p1_sizescore += piece_weights['L']
                        p1_count += 1
                    if controller == 2:
                        p2_sizescore += piece_weights['L']
                        p2_count += 1
                    continue

                controller = self.board[r, c, 1]
                if controller != 0:
                    if controller == 1:
                        p1_sizescore += piece_weights['M']
                        p1_count += 1
                    if controller == 2:
                        p2_sizescore += piece_weights['M']
                        p2_count += 1
                    continue

                controller = self.board[r, c, 0]
                if controller != 0:
                    if controller == 1:
                        p1_sizescore += piece_weights['S']
                        p1_count += 1
                    if controller == 2:
                        p2_sizescore += piece_weights['S']
                        p2_count += 1
                    continue

            p1_score = count_weights[p1_count] if p1_count > 0 else 0
            p2_score = count_weights[p2_count] if p2_count > 0 else 0

            if self.player == 1: #a threat from the opponent cannot be left unattended
                p2_score *= 1.1
            else:
                p1_score *= 1.1

            layer_score += (p1_score - p2_score)
            layer_score += (p1_sizescore - p2_sizescore)

            return layer_score

        score = 0

        # Rows
        for line in self.nonObstructedLines:
            score += evaluate_line(line)

        # Convert to current player's perspective
        if self.player == 2:
            score = -score

        return score

    def getMoves(self):
        return get_valid_moves(
            self.board, self.reserves, self.player
        )

    def applyMove(self, move):

        nBoard, nReserves = copy_state(
            self.board, self.reserves
        )

        execute_move(
            nBoard, nReserves, self.player, move
        )

        return BoardState(
            nBoard,
            nReserves,
            self.opponent,
            self.player,
            self.plies + 1,
            self.nonObstructedLines
        )

    def isEndgame(self):

        isOver, winner, _ = check_endgame(
            self.board,
            self.reserves,
            self.player,
            self.plies,
            ALLOW_MOVES
        )

        return isOver, winner

    def evaluateEndgame(self, isOver, winner):

        if winner == 0:
            return 0

        elif winner == self.player:
            return WIN_SCORE

        else:
            return -WIN_SCORE


class OutOfTime(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()

        self.name = "StudentAgent"
        self.calls = 0

    def step(self, board, reserves, player, opponent):

        self.start = time.perf_counter()

        # Reserve time for returning the move.
        available_time = min(
            TIME_CAP,
            STEP_TIME_LIMIT - TIME_MARGIN
        )

        if available_time <= 0:
            available_time = 0.01

        self.deadline = self.start + available_time

        self.node = 0
        self.calls += 1

        # Preserving the original ply-counter convention.
        plies = self.calls * 2

        state = BoardState(
            board, reserves, player, opponent, plies
        )

        move = self.iterative_deepening(
            state, MAX_DEPTH
        )

        if OUTOFTIME > 0:
            print(OUTOFTIME)

        return move

    def isOutOfTime(self):

        self.node += 1

        if time.perf_counter() >= self.deadline:
            OUTOFTIME += 1
            raise OutOfTime

    def iterative_deepening(self, boardstate, maxdepth):

        # Generate moves and establish a fallback.
        moves = boardstate.getMoves()

        if not moves:
            return random_move(
                boardstate.board,
                boardstate.reserves,
                boardstate.player
            )

        best_move = moves[0]

        try:

            # Check for immediate winning moves.
            safe_moves = []

            for move in moves:

                self.isOutOfTime()

                newState = boardstate.applyMove(move)

                self.isOutOfTime()

                isOver, winner = newState.isEndgame()

                self.isOutOfTime()

                if isOver and winner == boardstate.player:
                    return move

                # Exclude moves that allow an immediate opponent win.
                if not (isOver and winner == newState.player):
                    safe_moves.append(move)

            if safe_moves:
                moves = safe_moves

            random.shuffle(moves)

            # Iterative deepening.
            for depth in range(1, maxdepth + 1):

                chosen_move = None
                chosen_score = -np.inf

                # Previous best move is searched first.
                ordered_moves = moves[:]

                if best_move in ordered_moves:
                    ordered_moves.remove(best_move)
                    ordered_moves.insert(0, best_move)

                try:

                    for move in ordered_moves:

                        self.isOutOfTime()

                        newState = boardstate.applyMove(move)

                        score = -self.negamax(
                            newState,
                            -np.inf,
                            np.inf,
                            depth - 1
                        )

                        if score > chosen_score:
                            chosen_score = score
                            chosen_move = move

                except OutOfTime:

                    # Discard incomplete iteration.
                    break

                # Update only after completing the entire depth.
                if chosen_move is not None:

                    best_move = chosen_move

                    if best_move in moves:
                        moves.remove(best_move)

                    moves.insert(0, best_move)

        except OutOfTime:

            # Timeout during initial move analysis.
            # Return the legal fallback or last completed best move.
            pass

        return best_move

    def negamax(self, boardstate, alpha, beta, depth):

        self.isOutOfTime()

        isOver, winner = boardstate.isEndgame()

        self.isOutOfTime()

        if isOver:
            return boardstate.evaluateEndgame(
                isOver, winner
            )

        if depth <= 0:
            return boardstate.evaluateState()


        moves = boardstate.getMoves()

        self.isOutOfTime()

        if not moves:
            return 0

        value = -np.inf

        for move in moves:

            self.isOutOfTime()

            newState = boardstate.applyMove(move)

            potentialValue = -self.negamax(
                newState,
                -beta,
                -alpha,
                depth - 1
            )

            if potentialValue > value:
                value = potentialValue

            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return value