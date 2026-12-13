
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def create_fuzzy_system():

    # Input variables
    fraud_probability = ctrl.Antecedent(
        np.arange(0, 101, 1), "fraud_probability"
    )
    amount_risk = ctrl.Antecedent(
        np.arange(0, 101, 1), "amount_risk"
    )
    behavior_risk = ctrl.Antecedent(
        np.arange(0, 101, 1), "behavior_risk"
    )

    # Output variable
    overall_risk = ctrl.Consequent(
        np.arange(0, 101, 1), "overall_risk"
    )

    # Membership functions for inputs
    for variable in [
        fraud_probability,
        amount_risk,
        behavior_risk
    ]:
        variable["low"] = fuzz.trimf(
            variable.universe, [0, 0, 40]
        )
        variable["medium"] = fuzz.trimf(
            variable.universe, [20, 50, 80]
        )
        variable["high"] = fuzz.trimf(
            variable.universe, [60, 100, 100]
        )

    # Membership functions for output
    overall_risk["low"] = fuzz.trimf(
        overall_risk.universe, [0, 0, 30]
    )
    overall_risk["medium"] = fuzz.trimf(
        overall_risk.universe, [20, 50, 75]
    )
    overall_risk["high"] = fuzz.trimf(
        overall_risk.universe, [60, 80, 95]
    )
    overall_risk["very_high"] = fuzz.trimf(
        overall_risk.universe, [85, 100, 100]
    )

    # Fuzzy rules
    rules = [

        # High ANN fraud probability
        ctrl.Rule(
            fraud_probability["high"] &
            (amount_risk["high"] | behavior_risk["high"]),
            overall_risk["very_high"]
        ),

        ctrl.Rule(
            fraud_probability["high"],
            overall_risk["high"]
        ),

        # Medium ANN fraud probability
        ctrl.Rule(
            fraud_probability["medium"] &
            (amount_risk["high"] | behavior_risk["high"]),
            overall_risk["high"]
        ),

        ctrl.Rule(
            fraud_probability["medium"],
            overall_risk["medium"]
        ),

        # Low ANN probability but suspicious amount
        ctrl.Rule(
            fraud_probability["low"] &
            amount_risk["high"],
            overall_risk["medium"]
        ),

        # Low ANN probability but suspicious behaviour
        ctrl.Rule(
            fraud_probability["low"] &
            behavior_risk["high"],
            overall_risk["medium"]
        ),

        # Multiple independent risk indicators
        ctrl.Rule(
            amount_risk["high"] &
            behavior_risk["high"],
            overall_risk["high"]
        ),

        # Low ANN probability and moderate indicators
        ctrl.Rule(
            fraud_probability["low"] &
            (amount_risk["medium"] | behavior_risk["medium"]),
            overall_risk["low"]
        ),

        # Normal transactions
        ctrl.Rule(
            fraud_probability["low"] &
            amount_risk["low"] &
            behavior_risk["low"],
            overall_risk["low"]
        )
    ]

    return ctrl.ControlSystem(rules)


def assess_risk(
    fraud_probability,
    amount_risk,
    behavior_risk
):

    values = [
        fraud_probability,
        amount_risk,
        behavior_risk
    ]

    if any(
        not np.isfinite(float(value)) or
        float(value) < 0 or float(value) > 100
        for value in values
    ):
        raise ValueError("Risk inputs must be between 0 and 100.")

    simulation = ctrl.ControlSystemSimulation(
        create_fuzzy_system()
    )

    simulation.input["fraud_probability"] = float(
        fraud_probability
    )
    simulation.input["amount_risk"] = float(amount_risk)
    simulation.input["behavior_risk"] = float(behavior_risk)

    simulation.compute()

    score = float(simulation.output["overall_risk"])

    if score <= 30:
        category = "Low"
    elif score <= 70:
        category = "Medium"
    elif score <= 85:
        category = "High"
    else:
        category = "Very High"

    return {
        "risk_score": round(score, 2),
        "risk_category": category,
        "ann_probability": round(float(fraud_probability), 2),
        "amount_risk": round(float(amount_risk), 2),
        "behavior_risk": round(float(behavior_risk), 2)
    }


if __name__ == "__main__":

    examples = [
        ("Normal", 5, 10, 10),
        ("High Amount", 5, 90, 10),
        ("Suspicious Behaviour", 10, 20, 90),
        ("Suspicious", 65, 70, 65),
        ("High Risk", 95, 90, 95)
    ]

    for name, fraud, amount, behavior in examples:

        result = assess_risk(
            fraud,
            amount,
            behavior
        )

        print(name, ":", result)
