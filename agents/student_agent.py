"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time





class BoardState:
    #TODO optimize
    def __init__(self, board, reserves, player, opponent, plies = 0):
        """
        I created this class so we can optimize the helper functions if we want
        """
        self.plies = plies
        self.board = board
        self.reserves = reserves
        self.player = player
        self.opponent = opponent

    def evaluateState(self):
        """
        Heuristic evaluation
        """
        return 1

    def getMoves(self):
        return get_valid_moves(self.board, self.reserves, self.player)

    def applyMove(self, move):
        nBoard, nReserves = copy_state(self.board, self.reserves)
        execute_move(nBoard, nReserves, self.player, move)
        return BoardState(nBoard, nReserves, self.opponent, self.player, self.plies+1)#swappy swap

    def isEndgame(self):
        (isOver, winner, _) = check_endgame(self.board, self.reserves, self.player, self.plies, ALLOW_MOVES)
        return (isOver, winner)

    def evaluateEndgame(self, isOver, winner):
        if winner == 0:
            return 0 #draw

        elif winner == self.player:
            return 10000000

        else:
            return -10000000


def alphaBeta(boardstate: BoardState, depth: int):
    move, _ = negamax(boardstate, -np.inf, np.inf, depth)
    return move

def negamax(boardstate: BoardState, alpha: int, beta: int, depth: int):
    isOver, winner = boardstate.isWinning()
    if isOver:
        return None, boardstate.evaluateEndgame(isOver, winner)
    if depth <= 0:
        return None, boardstate.evaluateState()
    value = -np.inf
    choosenMove = None
    for move in boardstate.getMoves():
        _, potentialValue = negamax(boardstate.apply(move), -beta, -alpha, depth-1)

        potentialValue -= potentialValue

        if potentialValue > value:
            value = potentialValue
            choosenMove = move

        alpha = max(alpha, value)

        if alpha >= beta:
            break

    return choosenMove, value

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.


        #return random_move(board, reserves, player)
        return alphaBeta(BoardState(board, reserves, player, opponent), 5)#TODO implement iterative deepening
