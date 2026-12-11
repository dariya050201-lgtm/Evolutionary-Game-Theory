import random


class RandomSchedule:
    """Pre-generated random draws indexed by event position."""

    def __init__(self, seed, rounds=45, agents=6, generations=8, children=6):
        # Separate streams so audit draws and reproduction draws
        # do not affect one another.
        audit_rng = random.Random(seed + 3)
        reproduction_rng = random.Random(seed + 4)

        # One fixed audit draw per round and agent.
        self.audits = {
            (rnd, agent): audit_rng.random()
            for rnd in range(1, rounds + 1)
            for agent in range(agents)
        }

        # All reproduction events are reserved in advance,
        # including events that may not actually be needed.
        self.parent_picks = {}
        self.tie_breaks = {}
        self.mutation_decisions = {}
        self.mutation_strategies = {}

        for generation in range(1, generations + 1):
            for child in range(children):
                key = (generation, child)

                self.parent_picks[key] = (
                    reproduction_rng.randrange(agents),
                    reproduction_rng.randrange(agents),
                )
                self.tie_breaks[key] = reproduction_rng.random()
                self.mutation_decisions[key] = reproduction_rng.random()
                self.mutation_strategies[key] = reproduction_rng.random()

    def audit(self, rnd, agent):
        return self.audits[(rnd, agent)]

    def parents(self, generation, child):
        return self.parent_picks[(generation, child)]

    def tie_break(self, generation, child):
        return self.tie_breaks[(generation, child)]

    def mutation(self, generation, child):
        return self.mutation_decisions[(generation, child)]

    def mutation_strategy(self, generation, child, bank_size):
        value = self.mutation_strategies[(generation, child)]
        return min(int(value * bank_size), bank_size - 1)
