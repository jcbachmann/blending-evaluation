import copy
import random

from jmetal.core.problem import Problem
from jmetal.core.solution import Solution
from jmetal.util.generator import Generator


class RandomChoiceInjectorGenerator(Generator):
    def __init__(self, solutions: list[Solution]):
        self.solutions = solutions

    def new(self, _problem: Problem) -> Solution:
        return copy.deepcopy(random.choice(self.solutions))


class MultiGenerator(Generator):
    def __init__(self, weighted_generators: list[tuple[Generator, float]]):
        self.generators, self.weights = zip(*weighted_generators, strict=False)

    def new(self, problem: Problem) -> Solution:
        return random.choices(self.generators, weights=self.weights)[0].new(problem)
