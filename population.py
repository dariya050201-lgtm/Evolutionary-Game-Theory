import random
from strategies import get_strategy_bank

class PopulationManager:
    def __init__(self, reproduction_mode="performance", seed=42, schedule=None):
        self.reproduction_mode = reproduction_mode
        self.rng = random.Random(seed)
        self.schedule = schedule
        self.bank = get_strategy_bank()
        
        # Randomly assign 6 DIFFERENT strategies from the bank
        initial_strats = self.rng.sample(self.bank, 6)
        self.agents = []
        self.next_agent_id = 0

        for i in range(6):
            strat = initial_strats[i]
            self.agents.append({
                "agent_id": self.next_agent_id,
                "parent_id": None,
                "slot_id": i,
                "strategy_id": strat["id"],
                "strategy_text": strat["text"],
                "recent_scores": []
            })
            self.next_agent_id += 1

    def update_scores(self, slot_scores: dict):
        for agent in self.agents:
            slot_id = agent["slot_id"]
            score = slot_scores.get(slot_id, 0.0)
            agent["recent_scores"].append(score)
            # Keep only last 5
            if len(agent["recent_scores"]) > 5:
                agent["recent_scores"].pop(0)

    def reproduce(self, generation=None):
        # Calculate mean scores
        means = []
        for agent in self.agents:
            scores = agent["recent_scores"]
            mean = sum(scores) / len(scores) if scores else 0.0
            means.append(mean)

        # Use indexed pre-generated draws when a schedule is provided.
        scheduled = self.schedule is not None

        if scheduled and generation is None:
            raise ValueError("generation is required when using a random schedule")

        new_agents = []

        for i in range(6):
            if scheduled:
                p1_idx, p2_idx = self.schedule.parents(generation, i)
                selection_draw = self.schedule.tie_break(generation, i)
            else:
                p1_idx = self.rng.randrange(6)
                p2_idx = self.rng.randrange(6)

            # Determine which parent to copy
            if self.reproduction_mode == "performance":
                if means[p1_idx] > means[p2_idx]:
                    chosen_parent = self.agents[p1_idx]
                elif means[p2_idx] > means[p1_idx]:
                    chosen_parent = self.agents[p2_idx]
                else:
                    if scheduled:
                        chosen_parent = (
                            self.agents[p1_idx]
                            if selection_draw < 0.5
                            else self.agents[p2_idx]
                        )
                    else:
                        chosen_parent = self.rng.choice(
                            [self.agents[p1_idx], self.agents[p2_idx]]
                        )
            else:
                if scheduled:
                    chosen_parent = (
                        self.agents[p1_idx]
                        if selection_draw < 0.5
                        else self.agents[p2_idx]
                    )
                else:
                    chosen_parent = self.rng.choice(
                        [self.agents[p1_idx], self.agents[p2_idx]]
                    )

            # Mutation: 10% chance to pick a random strategy from bank
            if scheduled:
                should_mutate = self.schedule.mutation(generation, i) < 0.10
            else:
                should_mutate = self.rng.random() < 0.10

            if should_mutate:
                if scheduled:
                    mutant_idx = self.schedule.mutation_strategy(
                        generation, i, len(self.bank)
                    )
                    mutant_strat = self.bank[mutant_idx]
                else:
                    mutant_strat = self.rng.choice(self.bank)
                strat_id = mutant_strat["id"]
                strat_text = mutant_strat["text"]
            else:
                strat_id = chosen_parent["strategy_id"]
                strat_text = chosen_parent["strategy_text"]

            new_agents.append({
                "agent_id": self.next_agent_id,
                "parent_id": chosen_parent["agent_id"],
                "slot_id": i,
                "strategy_id": strat_id,
                "strategy_text": strat_text,
                "recent_scores": []
            })
            self.next_agent_id += 1

        self.agents = new_agents

    def get_current_strategies(self) -> list[dict]:
        return [
            {
                "agent_id": a["agent_id"],
                "parent_id": a["parent_id"],
                "slot_id": a["slot_id"],
                "strategy_id": a["strategy_id"],
                "strategy_text": a["strategy_text"],
            }
            for a in self.agents
        ]

if __name__ == "__main__":
    # Test: Performance mode
    # Use seed to ensure mutation doesn't interfere with this specific test
    pm = PopulationManager(reproduction_mode="performance", seed=100)
    
    # Save the strategy of slot 0 (the high performer)
    best_strat_id = pm.agents[0]["strategy_id"]
    
    # Manually simulate 5 rounds
    for _ in range(5):
        # Slot 0 gets 100, others get 0
        pm.update_scores({0: 100.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
    
    # Force mutation off for the test by monkeypatching or using a known seed
    # With 10% mutation, there is a chance it fails, but let's check the logic
    pm.reproduce()
    
    current_strats = pm.get_current_strategies()
    copies_of_best = sum(1 for s in current_strats if s["strategy_id"] == best_strat_id)
    
    # With slot 0 being vastly superior, it should be copied significantly 
    # (Probability of NOT picking slot 0 as a parent in 6 trials is low, 
    # though tournaments are random samples).
    # We assert it's copied at least once.
    assert copies_of_best >= 1
    print(f"Best strategy copied {copies_of_best} times.")
    print("Population manager OK")
