"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

import random

MAX_DEPTH = 2
TIME_CAP = 1.0
WIN_SCORE = 1000000

class BoardState:
    #TODO optimize
    def __init__(self, board, reserves, player, opponent, plies):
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
        print("hey?")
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
            return WIN_SCORE

        else:
            return -WIN_SCORE

class OutOfTime(Exception):
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        self.start = time.perf_counter()
        self.calls += 1
        self.node = 0

        plies = self.calls * 2

        #return random_move(board, reserves, player)
        move = self.iterative_deepening(BoardState(board, reserves, player, opponent, plies), MAX_DEPTH)
        print(f"finished with time{time.perf_counter() - self.start}")
        return move


    def iterative_deepening(self, boardstate: BoardState, maxdepth: int):
        moves = boardstate.getMoves()
        random.shuffle(moves)
        checked_if_winning_or_loosing = False
        moves_to_remove = set()

        for depth in range (1, maxdepth +1):
            choosenMove = None
            choosenMoveScore = -np.inf
            for move in moves:
                newState = boardstate.applyMove(move)

                if not checked_if_winning_or_loosing:
                    isOver, winner = newState.isEndgame()
                    if isOver:
                        if winner == boardstate.player:
                            return move
                        elif winner == newState.player:
                            moves_to_remove.add(move)
                            continue
                try:
                    moveScore = -self.negamax(newState, -np.inf, np.inf, depth)
                    if moveScore > choosenMoveScore or move == choosenMove:
                        choosenMoveScore = moveScore
                        choosenMove = move
                except OutOfTime:
                    break

            moves.remove(choosenMove)
            moves.insert(0, choosenMove)
            if not checked_if_winning_or_loosing:
                moves = [m for m in moves if m not in moves_to_remove]
                print("init finished")
            checked_if_winning_or_loosing = True

        return move

    def isOutOfTime(self):
        self.node += 1
        if self.node % 1024 == 0:
            if time.perf_counter() - self.start > TIME_CAP:
                raise OutOfTime
            
    def negamax(self, boardstate: BoardState, alpha: int, beta: int, depth: int):

        isOver, winner = boardstate.isEndgame()
        if isOver:
            return boardstate.evaluateEndgame(isOver, winner)

        if depth <= 0:
            return boardstate.evaluateState()

        self.isOutOfTime()

        value = -np.inf
        for move in boardstate.getMoves():
            potentialValue = -self.negamax(boardstate.applyMove(move), -beta, -alpha, depth-1)

            if potentialValue > value:
                value = potentialValue

            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return value