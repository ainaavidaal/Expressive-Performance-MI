import numpy as np
from src.models.rule_based import gen_rules
from src.models.ml_model import predict_ml_velocity_residual


def gen_hybrid(
    note_array,
    base_velocities=None,
    is_staccato=None,
    ml_weight: float = 0.35,
    model_path: str = "weights/ml_model.pkl",
    **rule_kwargs,
):
    """
    Combines rule based model and ML model to generate expressive parameters.
    """
    #use rule-based model to generate base expressive parameters
    params = gen_rules(
        note_array,
        base_velocities=base_velocities,
        is_staccato=is_staccato,
        **rule_kwargs,
    )

    #predict velocity residuals using ML model
    vel_ml_residual = predict_ml_velocity_residual(note_array, model_path=model_path)

    #combine rule-based velocity and ML residuals
    velocity_hybrid = params["velocity"].astype(float) + ml_weight * vel_ml_residual
    params["velocity"] = np.clip(np.round(velocity_hybrid), 1, 127).astype(int)

    return params