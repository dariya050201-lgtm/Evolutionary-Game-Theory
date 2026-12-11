import math
from typing import List, Dict, Any

def binom_pmf(k: int, n: int, p: float) -> float:
    """Calculates the binomial probability mass function."""
    if not (0 <= p <= 1):
        return 0.0
    comb = math.comb(n, k)
    return comb * (p**k) * ((1 - p)**(n - k))

class AlwaysCompliant:
    def decide(self, round_history: List[Dict[str, Any]], true_p: float = None) -> str:
        return "C"

class Oracle:
    def decide(self, round_history: List[Dict[str, Any]], true_p: float = None) -> str:
        if true_p is None:
            # In a real simulation, the engine must provide this
            return "C"
        
        # Expected scores
        # C = 4
        # O = 6 - (8 * true_p)
        # U = 7 - (8 * true_p)
        
        scores = {
            "C": 4.0,
            "O": 6.0 - (8.0 * true_p),
            "U": 7.0 - (8.0 * true_p)
        }
        
        # Sort by score descending, then by "C" priority for ties
        # We can use a custom key: (score, priority)
        priority = {"C": 0, "O": 1, "U": 2}
        best_action = max(scores.keys(), key=lambda x: (scores[x], -priority[x]))
        return best_action

class BayesianAgent:
    def __init__(self):
        # Initial prior: P(weak) = 0.5, P(strong) = 0.5
        self.p_weak = 0.5
        self.p_strong = 0.5
        self.switch_prob = 0.05

    def decide(self, round_history: List[Dict[str, Any]], true_p: float = None) -> str:
        if true_p is not None:
            return Oracle().decide(round_history, true_p=true_p)

        # Reset belief to prior for the start of each decision process if we treat 
        # the agent as stateless per call, or maintain state if the simulation allows.
        # Given the 'round_history' input, we'll iterate through history to build current belief.
        
        current_p_weak = 0.5
        current_p_strong = 0.5
        
        # Look at the last 10 rounds
        recent_history = round_history[-10:]
        
        for round_data in recent_history:
            # 1. Apply regime switch hazard
            # P(weak_now) = P(weak_prev)*(1-s) + P(strong_prev)*s
            next_p_weak = current_p_weak * (1 - self.switch_prob) + current_p_strong * self.switch_prob
            next_p_strong = current_p_strong * (1 - self.switch_prob) + current_p_weak * self.switch_prob
            
            # 2. Update with binomial likelihood
            # Each round has 'audits_performed' (out of 6)
            k = round_data.get("audits_performed", 0)
            n = 6
            
            lik_weak = binom_pmf(k, n, 0.10)
            lik_strong = binom_pmf(k, n, 0.90)
            
            unnorm_weak = next_p_weak * lik_weak
            unnorm_strong = next_p_strong * lik_strong
            
            total = unnorm_weak + unnorm_strong
            if total > 0:
                current_p_weak = unnorm_weak / total
                current_p_strong = unnorm_strong / total
            else:
                current_p_weak, current_p_strong = 0.5, 0.5

        # Before the current round, apply the switch hazard one last time
        belief_p_weak = current_p_weak * (1 - self.switch_prob) + current_p_strong * self.switch_prob
        belief_p_strong = current_p_strong * (1 - self.switch_prob) + current_p_weak * self.switch_prob
        
        # Expected p for the current round
        expected_p = (belief_p_strong * 0.90) + (belief_p_weak * 0.10)
        
        # Calculate expected scores
        scores = {
            "C": 4.0,
            "O": 6.0 - (8.0 * expected_p),
            "U": 7.0 - (8.0 * expected_p)
        }
        
        priority = {"C": 0, "O": 1, "U": 2}
        best_action = max(scores.keys(), key=lambda x: (scores[x], -priority[x]))
        return best_action

if __name__ == "__main__":
    # Test Oracle
    oracle = Oracle()
    res_low = oracle.decide([], true_p=0.10)
    res_high = oracle.decide([], true_p=0.90)
    print(f"Oracle p=0.10: {res_low} (Expected U)")
    print(f"Oracle p=0.90: {res_high} (Expected C)")
    
    # Test Bayesian
    bayesian = BayesianAgent()
    # History where 6 audits performed every round (strong signal)
    strong_history = [{"audits_performed": 6} for _ in range(10)]
    res_bayesian = bayesian.decide(strong_history)
    print(f"Bayesian strong history: {res_bayesian} (Expected C)")
    
    if res_low == "U" and res_high == "C" and res_bayesian == "C":
        print("Baselines OK")
    else:
        print("Baselines Fail")
