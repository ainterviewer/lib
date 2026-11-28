from enum import StrEnum


class DiceStrategy(StrEnum):
    DESCRIPTIVE = "descriptive"
    IDIOGRAPHIC = "idiographic"
    CLARIFYING = "clarifying"
    EXPLANATORY = "explanatory"


class ProbingStrategy(StrEnum):
    """How the probes are written.

    The probe asked is always the standard one, whichever strategies are set.
    The DICE strategies run beside it for evaluation: what each writes is not
    used in the interview, but stored as a `dice_probe` task (`reason` the
    strategy, `response` its probe) under the message id the standard probe
    is asked as, to compare the two later.
    """

    STANDARD = "standard"
    DICE_MASTER_TO_ONE_PROBE = "dice_master_to_one_probe"
    DICE_ENSEMBLE_TO_MASTER_PROBE = "dice_ensemble_to_master_probe"
    DICE_MASTER_TO_ENSEMBLE_TO_ONE_PROBE = "dice_master_to_ensemble_to_one_probe"
