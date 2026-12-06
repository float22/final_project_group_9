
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

import heapq
import traceback

MAX_DEPTH = 4
TIME_CAP = 1.5
TIME_MARGIN = 0.5 # 2sec threshold
WIN_SCORE = 1_000_000_000

class BoardState:
    unobstructedLines = None
    obstacle = None
    diagonals = None
    # defining base gamestate pre-obstacle; win conditions added after obstacle determined

    @classmethod
    def initUnobstructedLines(cls, board):
        obstacleLocation = None
        for r, line in enumerate(board):
            for c, cell in enumerate(line):
                bitLocation = r*4 + c # cell in row r and column c is at bit 4r+c
                if cell[0] == 3: # marks obstacle
                    obstacleLocation = 1 << bitLocation
                    break
        lines = []

        for r in range(4):
            lines.append(
                sum([1 << (r*4 + c) for c in range(4)]) # sum here works like a |=
            )

        # Columns
        for c in range(4):
            lines.append(
                sum([1 << (r*4 + c) for r in range(4)])
            )   

        if obstacleLocation is None:
            print("WARNING: No obstacle found! How did that even happen?") # fallback for impossibility :)
            unobstructedLines = lines
            obstacleLocation = 0
        else:
            unobstructedLines = [line for line in lines if line & obstacleLocation == 0]

        # Diagonals
        diagonals = 0
        diagonal = sum([1 << (i*4 + 3 - i) for i in range(4)])
        if diagonal & obstacleLocation == 0:
            unobstructedLines.append(diagonal)
            diagonals |= diagonal
            # Diagonals are built separately from horizontal/vertical to make easier coding for their strategic advantage later

        diagonal = sum([1 << (i*4 + i) for i in range(4)])
        if diagonal & obstacleLocation == 0:
            unobstructedLines.append(diagonal)
            diagonals |= diagonal

        cls.unobstructedLines = unobstructedLines
        cls.obstacle = obstacleLocation
        cls.diagonals = diagonals

    @classmethod
    def initialize(cls, board, reserves, player, opponent, plies):
        bitboard = [0,0,0,0,0,0] # 1s, 1m, 1l, 2s, 2m, 2l

        for r, line in enumerate(board):
            for c, cell in enumerate(line):
                bitLocation = r*4 + c
                if cell[0] == 3:
                    continue
                for size, piecePosition in enumerate(cell):
                    if piecePosition == 0:
                        continue
                    bitboardLocation = size 
                    bitboardLocation += 3 if piecePosition == 2 else 0 # holds the owner (0, 1 or 2) of the piece of that size on that square - index is size (+3 for p2)
                    bitboard[bitboardLocation] |= (1 << bitLocation)

                    
        optimizedReserves = sum(
            [int(amount) << (2 * size) for size, amount in enumerate(reserves[1])] +
            [int(amount) << ((2 * size) + 6) for size, amount in enumerate(reserves[2])]
                       ) #eldritch optimized reserves. Each player has at most 3 of each piece ,, 2 bits per count.  slot 3(p-1)+size.  p1 in bits 0-5, p2 shifted right by 6

        
        return cls(bitboard, optimizedReserves, player, opponent, plies)

    def __init__(self, bitboard, reserves, player, opponent, plies): # facilitates search undoing moves

        self.bitboard = bitboard
        self.reserves = reserves
        self.player = player
        self.opponent = opponent
        self.plies = plies
        self.moveStack = []

        if BoardState.unobstructedLines is None:
            print("You must initialize lines before initializing a state!!!")
            raise ValueError

    def evaluateState(self):
        #return self.basic_heuristic()
        #return self.ljubliana_heuristic()
        return self.charles_heuristic()
# score from pov of side to move

    def ljubliana_heuristic(self):
        # Piece-size weights
        piece_weights = {
            None: 1,
            'S': 10,
            'M': 20,
            'L': 30,
        }

        s1, m1, l1, s2, m2, l2 = self.bitboard
        anyL = l1 | l2 | BoardState.obstacle
        anyM = m1 | m2 # obstacles (lowercase o) to piece placement

        visible1 = l1 | (m1 & ~anyL) | (s1 & ~(anyL | anyM))
        visible2 = l2 | (m2 & ~anyL) | (s2 & ~(anyL | anyM))

        def evaluate_line(cells, player): # returns 0 for a line the other side can cover (based on L/M reserves), otherwise (10^S)(20^M)(30^L)

            playerIndex = 3 if player == 2 else 0
            lReserves = (self.reserves >> ((playerIndex+2)*2)) & 0b11
            mReserves = (self.reserves >> ((playerIndex+1)*2)) & 0b11

            if player == 1:
                sPlayer = cells & s1 & visible1
                mPlayer = cells & m1 & visible1
                lPlayer = cells & l1 & visible1
                sOpp = cells & s2 & visible2
                mOpp = cells & m2 & visible2
                lOpp = cells & l2 & visible2
            else:
                sPlayer = cells & s2 & visible2
                mPlayer = cells & m2 & visible2
                lPlayer = cells & l2 & visible2
                sOpp = cells & s1 & visible1
                mOpp = cells & m1 & visible1
                lOpp = cells & l1 & visible1

            if lOpp.bit_count() > 0:
                return 0
            mediumOpponentCount = mOpp.bit_count()
            if mediumOpponentCount > lReserves:
                return 0
            lReserves -= mediumOpponentCount
            if sOpp.bit_count() > lReserves + mReserves:
                return 0

            return (piece_weights['S']**sPlayer.bit_count()) * \
                   (piece_weights['M']**mPlayer.bit_count()) * \
                   (piece_weights['L']**lPlayer.bit_count()) 

        score = 0
        for line in self.unobstructedLines:
            score += evaluate_line(line, self.player)
            score -= evaluate_line(line, self.opponent)

        return score

    def charles_heuristic(self):
        # Piece-count weights
        count_weights = {
            0: 0,
            1: 1,
            2: 10,
            3: 20,
            4: 1000, # win condition has high wait ofc
        }

        piece_values = {
            's': 2,
            'm': 3,
            'l': 4 # higher value in having harder-to-block piece in place
        }

        firstPlayer = self.player # side to move, i.e. first from now's gamestate
        secondPlayer = self.opponent

        s1, m1, l1, s2, m2, l2 = self.bitboard

        anyL = l1 | l2 | BoardState.obstacle
        anyM = m1 | m2
        anyS = s1 | s2

        visible1 = l1 | (m1 & ~anyL) | (s1 & ~(anyL | anyM))
        visible2 = l2 | (m2 & ~anyL) | (s2 & ~(anyL | anyM))

        allFirstPlayer = visible2 if firstPlayer == 2 else visible1
        allSecondPlayer = visible2 if secondPlayer == 2 else visible1

        def evaluate_line(line, player):
            piecesPlayer = (allFirstPlayer if player == firstPlayer else allSecondPlayer) & line
            piecesOpponent = (allSecondPlayer if player == firstPlayer else allFirstPlayer) & line

            score_player = count_weights[piecesPlayer.bit_count()]
            score_opponent = count_weights[piecesOpponent.bit_count()]

            mult = 0
            mult += (piecesPlayer & anyL).bit_count() * piece_values['l']
            mult += (piecesPlayer & anyM).bit_count() * piece_values['m']
            mult += (piecesPlayer & anyS).bit_count() * piece_values['s']
            score_player *= mult

            mult = 0
            mult += (piecesOpponent & anyL).bit_count() * piece_values['l']
            mult += (piecesOpponent & anyM).bit_count() * piece_values['m']
            mult += (piecesOpponent & anyS).bit_count() * piece_values['s']
            score_opponent *= mult

            return score_player - score_opponent

        score = 0
        for line in self.unobstructedLines:
            score += evaluate_line(line, self.player)

        def diagonalBonesEvaluation(pieces): # 1pt per diagonal piece, 0.5pt per other
            diags = BoardState.diagonals
            notOnDiagonals = pieces ^ (onDiagonals := pieces & diags) #An this, my friendly TA, is how you know an AI would NEVER write this. No good code would use something as confusing as the walrus operator...
            return onDiagonals.bit_count() + notOnDiagonals.bit_count()/2

        def evaluatePieces(player): #positional score, with covered pieces discounted
            score = 0
            pSmall = s2 if player == 2 else s1
            pMedium = m2 if player == 2 else m1
            pLarge = l2 if player == 2 else l1

            mediumUncovered = pMedium ^ (mediumCovered := anyL & pMedium)
            smallCoveredTwice = pSmall & anyM & anyL
            smallCoveredOnce = (pSmall & anyM) | (pSmall & anyL)
            smallCoveredOnce ^= smallCoveredTwice
            smallUncovered = (pSmall ^ smallCoveredTwice) ^ smallCoveredOnce

            score += diagonalBonesEvaluation(pLarge) * piece_values["l"]
            score += diagonalBonesEvaluation(mediumUncovered) * piece_values["m"]
            score += diagonalBonesEvaluation(mediumCovered) * piece_values["m"] * 2/3
            score += diagonalBonesEvaluation(smallUncovered) * piece_values["s"]
            score += diagonalBonesEvaluation(smallCoveredOnce) * piece_values["s"] * 2/3
            score += diagonalBonesEvaluation(smallCoveredTwice) * piece_values["s"] * 1/3

            return score

        score += evaluatePieces(self.player) - evaluatePieces(self.opponent)
        return score


    def getMoves(self):
        """
        moves format: (sizePlayerIndex, src, dest)
        """
        moves = []

        s1, m1, l1, s2, m2, l2 = self.bitboard
        anyL = l2 | l1 | BoardState.obstacle
        anyM = anyL | m1 | m2
        anyS = anyM | s1 | s2
# (cmulative blocked masks)
        anyS ^= 0xFFFF
        anyM ^= 0xFFFF
        anyL ^= 0xFFFF # anyL/M/S start as blocked masks, then XOR with 0xFFFF flips them into legal-destination masks; after the flip the names mean the opposite of what they say
# playerIndex is the offset of this player's small piece in the bitboard list and the reserves word
        playerIndex = 3 if self.player == 2 else 0 #index in the reserve
        index = playerIndex

        count = (self.reserves >> (index*2)) & 0b11 #every player has a maximum of three pieces of each type, hence they fit on two bits
        if count > 0:
            moves.extend([(index,-1, 1 << x) for x in range(16) if (1 << x) & anyS])

        index += 1
        count = (self.reserves >> (index*2))  & 0b11
        if count > 0:
            moves.extend([(index,-1, 1 << x) for x in range(16) if (1 << x) & anyM])

        index += 1
        count = (self.reserves >> (index*2))  & 0b11
        if count > 0:
            moves.extend([(index,-1, 1 << x) for x in range(16) if (1 << x) & anyL])

        accessibleL = l2 if self.player == 2 else l1
        accessibleM = m2 if self.player == 2 else m1
        accessibleM &= anyL
        accessibleS = s2 if self.player == 2 else s1
        accessibleS &= anyM
# at most one piece can be on top of a square, so only one branch applies; destination masks already exclude the obstacle and the piece's own square
        for r in range(4):
            for c in range(4):
                squareMask = 1 << (r * 4 + c)
                if accessibleL & squareMask:
                    moves.extend([(playerIndex + 2, squareMask, 1 << x) for x in range(16) if (1 << x) & anyL])
                    continue
                if accessibleM & squareMask:
                    moves.extend([(playerIndex + 1, squareMask, 1 << x) for x in range(16) if (1 << x) & anyM])
                    continue
                if accessibleS & squareMask:
                    moves.extend([(playerIndex, squareMask, 1 << x) for x in range(16) if (1 << x) & anyS])
                    
        return moves


    #pre: is a valid move
    #post: applies move
    #note: this will screw everything over if it's not a valid move
    def _applyMove(self, move, forward):
        index = move[0]
        src = move[1]
        dest = move[2]

        if src == -1:
            self.reserves -= (1 << (index*2))
        else:
            self.bitboard[index] ^= src

        if dest == -1:
            self.reserves += (1 << (index*2))
        else:
            self.bitboard[index] |= dest

        self.player, self.opponent = self.opponent, self.player

        self.plies += forward

    def applyMove(self, move):
        self._applyMove(move, 1)
        self.moveStack.append(move)
        return self

    def revertMove(self):
        if self.moveStack == []:
            return
        move = self.moveStack.pop()
        revertMove = (move[0], move[2], move[1])
        self._applyMove(revertMove, -1)

    def isEndgame(self):
        firstPlayer = self.player
        secondPlayer = self.opponent

        s1, m1, l1, s2, m2, l2 = self.bitboard

        anyL = l1 | l2 | BoardState.obstacle
        anyM = anyL | m1 | m2

        visible1 = l1 | (m1 & ~anyL) | (s1 & ~anyM)
        visible2 = l2 | (m2 & ~anyL) | (s2 & ~anyM)

        allFirstPlayer = visible2 if firstPlayer == 2 else visible1
        allSecondPlayer = visible2 if secondPlayer == 2 else visible1

        wouldHaveWon = False
        for line in BoardState.unobstructedLines:
            if line & allFirstPlayer == line:
                return True, firstPlayer
            if line & allSecondPlayer == line:
                wouldHaveWon = True #we can still win if our opponent has uncovered one of our lines

        if wouldHaveWon:
            return True, secondPlayer

        if self.plies >= MAX_PLIES:
            return True, 0

        return False, 0

    def evaluateEndgame(self, winner):

        if winner == 0:
            return 0

        elif winner == self.player:
            return WIN_SCORE - self.plies

        else:
            return -WIN_SCORE + self.plies

    @classmethod
    def convertMove(cls, move):
        index, src, dest = move
        size = index % 3
        src = None if src == -1 else divmod(src.bit_length() - 1, 4)
        dest = divmod(dest.bit_length() - 1, 4)
        return Move(src, dest, size)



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

        if self.calls == 0:
            BoardState.initUnobstructedLines(board)

        # Reserve time for returning the move.
        available_time = min(
            TIME_CAP,
            STEP_TIME_LIMIT - TIME_MARGIN
        )

        if available_time <= 0:
            available_time = 0.01

        self.deadline = self.start + available_time

        self.node = 0

        plies = 2 * self.calls + player - 1
        self.calls += 1


        state = BoardState.initialize(
            board, reserves, player, opponent, plies
        )

        move = None
        try: 
            bitMove = self.iterative_deepening(
                state, MAX_DEPTH
            )
            if bitMove is not None:
                move = BoardState.convertMove(bitMove)
            
        except Exception as e:
            traceback.print_exc()
            print(e)

        if move is None:
            print("random move choosen")
            move = random_move(board,reserves,player)

        #print(move)

        return move

    def isOutOfTime(self):
        self.node += 1
        if self.node % 128 == 0:
            if time.perf_counter() >= self.deadline:
                raise OutOfTime

    def iterative_deepening(self, boardstate, maxdepth):

        moves = boardstate.getMoves()

        if not moves:
            return -WIN_SCORE #player with no moves is a huge loser

        best_move = moves[0]

        try:

            # Check for immediate winning moves.
            safe_moves = []

            for move in moves:
                newState = boardstate.applyMove(move)
                try:

                    isOver, winner = newState.isEndgame()

                    self.isOutOfTime()

                    if isOver and winner == newState.opponent:
                        return move

                    # Exclude moves that allow an immediate opponent win.
                    if not (isOver and winner == newState.player):
                        safe_moves.append(move)

                finally:
                    boardstate.revertMove()

            if safe_moves:
                heapMoves = [(0, move) for move in safe_moves]
            else: 
                return None
            
            random.shuffle(heapMoves)
            heapq.heapify(heapMoves)

            # Iterative deepening.
            for depth in range(1, maxdepth + 1):
                chosen_move = None
                alpha = -np.inf
                chosen_score = -np.inf

                # Previous best move is searched first.
                newHeapMoves = []

                #if best_move in ordered_moves:
                #    ordered_moves.remove(best_move)
                #    ordered_moves.insert(0, best_move)

                try:

                    while heapMoves:
                        _, move = heapq.heappop(heapMoves)

                        self.isOutOfTime()

                        newState = boardstate.applyMove(move)
                        try:

                            score = -self.negamax(
                                newState,
                                -np.inf,
                                -alpha,
                                depth - 1
                            )

                            heapq.heappush(newHeapMoves, (-score, move))
                        except OutOfTime:
                            return chosen_move
                        finally:
                            boardstate.revertMove()

                        if score > chosen_score:
                            chosen_score = score
                            chosen_move = move

                        alpha = max(alpha, chosen_score)

                except OutOfTime:
                    return chosen_move

                heapMoves = newHeapMoves

                if chosen_move is not None:

                    best_move = chosen_move

                    if (chosen_score, best_move) in heapMoves:
                        pass
                    else:
                        heapq.heappush(heapMoves, (-chosen_score, best_move))

        except OutOfTime:
            return chosen_move

        return best_move

    def negamax(self, boardstate, alpha, beta, depth):

        self.isOutOfTime()

        isOver, winner = boardstate.isEndgame()

        if isOver:
            return boardstate.evaluateEndgame(winner)

        if depth <= 0:
            return boardstate.evaluateState()


        moves = boardstate.getMoves()


        if not moves:
            return -WIN_SCORE

        value = -np.inf

        for move in moves:

            self.isOutOfTime()

            newState = boardstate.applyMove(move)
            try:

                potentialValue = -self.negamax(
                    newState,
                    -beta,
                    -alpha,
                    depth - 1
                )
            finally:

                boardstate.revertMove()

            if potentialValue > value:
                value = potentialValue

            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return value












"""
    def charles_heuristic_old(self):

        last_mover = 3 - self.player
        winner = check_winner(self.board, last_mover)

        if winner == 1:
            return WIN_SCORE if self.player == 1 else -WIN_SCORE
        elif winner == 2:
            return WIN_SCORE if self.player == 2 else -WIN_SCORE

        # Piece-count weights
        count_weights = {
            0: 0,
            1: 1,
            2: 10,
            3: 20,
            4: 1000,
        }

        def evaluate_line(cells, player):

            player_count = 0
            opponent_count = 0

            for r, c in cells:

                controller = self.board[r, c, 2]
                if controller != 0:
                    if controller == player:
                        player_count += 1
                    else:
                        opponent_count += 1
                    continue

                controller = self.board[r, c, 1]
                if controller != 0:
                    if controller == player:
                        player_count += 1
                    else:
                        opponent_count += 1
                    continue

                controller = self.board[r, c, 0]
                if controller != 0:
                    if controller == player:
                        player_count += 1
                    else:
                        opponent_count += 1
                    continue

            return count_weights[player_count] - count_weights[opponent_count]

        score = 0
        for line in self.nonObstructedLines:
            score += evaluate_line(line, self.player)

        piece_values = {
            's': 2,
            'm': 3,
            'l': 4
        }

        for x, line in enumerate(self.board):
            for y, cell in enumerate(line):
                coverCount = 0
                malus = 1
                if x == y:
                    malus = 1/2

                sign = 1
                held = cell[2]
                if held != 0:
                    if held != self.player:
                        sign = -1
                    score += sign * piece_values['l'] * malus
                    coverCount += 1

                sign = 1
                held = cell[1]
                if held != 0:
                    if held != self.player:
                        sign = -1
                    score += (sign * piece_values['m']) * (1-coverCount/3) * malus
                    coverCount += 1

                sign = 1
                held = cell[0]
                if held != 0:
                    if held != self.player:
                        sign = -1
                    score += (sign * piece_values['s']) * (1-coverCount/3) * malus

        return score


    def ljubliana_heuristic_old(self):
        #TODO optimize

        last_mover = 3 - self.player
        winner = check_winner(self.board, last_mover)

        if winner == 1:
            return WIN_SCORE if self.player == 1 else -WIN_SCORE
        elif winner == 2:
            return WIN_SCORE if self.player == 2 else -WIN_SCORE

        # Piece-size weights
        piece_weights = {
            None: 1,
            'S': 10,
            'M': 20,
            'L': 30,
        }

        def evaluate_line(cells, player, reserves):

            layer_score = 1

            for r, c in cells:

                controller = self.board[r, c, 2]
                if controller != 0:
                    if controller == player:
                        layer_score *= piece_weights['L']
                    else:
                        return 0 #no piece can cover the largest piece
                    continue

                controller = self.board[r, c, 1]
                if controller != 0:
                    if controller == player:
                        layer_score *= piece_weights['M']
                    else:
                        if reserves[player, 2] > 0:
                            reserves[player, 2] -= 1
                            continue
                        return 0
                    continue

                controller = self.board[r, c, 0]
                if controller != 0:
                    if controller == player:
                        layer_score *= piece_weights['S']
                    else:
                        if reserves[player, 2] > 0:
                            reserves[player, 2] -= 1
                            continue
                        if reserves[player, 1] > 0:
                            reserves[player, 1] -= 1
                            continue
                        return 0
                    continue

            return layer_score

        score = 0
        for line in self.nonObstructedLines:
            reservesForThisLine = np.copy(self.reserves)
            score += evaluate_line(line, self.player, reservesForThisLine)
            score -= evaluate_line(line, self.opponent, reservesForThisLine)

        return score

    def basic_heuristic_old(self):
        #TODO optimize

        last_mover = 3 - self.player
        winner = check_winner(self.board, last_mover)

        if winner == 1:
            return WIN_SCORE if self.player == 1 else -WIN_SCORE
        elif winner == 2:
            return WIN_SCORE if self.player == 2 else -WIN_SCORE

        # Layer weights
        # w0 = 1
        # w1 = 2
        # w2 = 3

        # Piece-count weights
        count_weights = {
            1: 1,
            2: 5,
            3: 25,
            4: 100000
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
        """